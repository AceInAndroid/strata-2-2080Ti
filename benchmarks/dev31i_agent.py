"""Two-client SM75 regression. Pass a fresh engine log, adapter and synthetic retrieval fixture."""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time
import threading


def run(log, request, messages, expected, shorts, record, rounds=20):
    """request(client, messages, max_tokens) returns a streaming benchmark result."""
    offset = log.stat().st_size

    def trace():
        with log.open('rb') as stream:
            stream.seek(offset)
            return stream.read().decode('utf8', 'replace')

    def short(i):
        count, text, answer = shorts[i % len(shorts)]
        r = request(1, [{'role': 'user', 'content': text}], 32)
        record('short', i, r)
        if not (r['ok'] and r['content'] == answer and r['finish_reason'] == 'stop'
                and not r['reasoning'] and r['usage']['prompt_tokens'] == count):
            raise ValueError('short answer mismatch')

    def check(i, r):
        record('long', i, r)
        raw = r['content'].strip()
        fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', raw, re.S)
        if not (r['ok'] and r['finish_reason'] == 'stop' and not r['reasoning']
                and json.loads(fence[1] if fence else raw) == expected):
            raise ValueError('long answer mismatch')
        if not 225000 <= r['usage']['prompt_tokens'] <= 260000:
            raise ValueError('unexpected input size')
        messages.extend([dict(role='assistant', content=r['content']),
                         dict(role='user', content=f'Tool run {i+1} is complete. Return the same three original LOOKUP values in one JSON object with keys alpha, beta, gamma. No explanation.')])

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(request, 0, messages, 128)
        for i in range(2):
            until = time.monotonic() + 30
            while len(re.findall(r'shale-ready-kv n=22\d{4} ', trace())) <= i:
                if first.done() or time.monotonic() > until:
                    raise RuntimeError('long prefill did not start or resume')
                time.sleep(.05)
            time.sleep(3)
            short(i)
        check(0, first.result())
        saved = [int(x) for x in re.findall(r'shale-yield at=(\d+)', trace())]
        resumed = [int(x) for x in re.findall(r'shale-ready-kv n=22\d{4} resume=(\d+)', trace())]
        print('yield', saved, 'resume', resumed, flush=True)
        if len(saved) != 2 or resumed != [0, *saved] or not 0 < saved[0] < saved[1]:
            raise RuntimeError('lost or untested yield')
        for i in range(1, rounds + 1):
            time.sleep([1, 3, 5, 10][(i-1) % 4])
            start = len(trace())
            if i % 2:
                short(i+1)
                r = request(0, messages, 128)
            else:
                pending = pool.submit(request, 0, messages, 128)
                time.sleep(.15)
                short(i+1)
                r = pending.result()
            check(i, r)
            hits = re.findall(r'shale-ready-kv n=2\d{5} resume=(\d+)', trace()[start:])
            if not hits or int(hits[0]) < 224000:
                raise RuntimeError(f'long cache miss on turn {i}: {hits}')
        # Longer overlapping outputs expose decode stalls hidden by short probes.
        for i in range(3):
            def copy(client):
                start = 1000 + i * 200 + client * 1000
                values = list(range(start, start + 80))
                prompt = 'Copy this JSON array exactly. Output only the array.\n' + json.dumps(values)
                history = messages[:-1] if not client else []
                gate.wait(10)
                r = request(client, history + [dict(role='user', content=prompt)], 640)
                record('copy'+str(client), i, r)
                raw = r['content'].strip()
                fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', raw, re.S)
                return (r['ok'] and r['finish_reason'] == 'stop' and not r['reasoning']
                        and json.loads(fence[1] if fence else raw) == values)
            start_log = len(trace())
            gate = threading.Barrier(2)
            if not all(list(pool.map(copy, (0, 1)))):
                raise ValueError('concurrent copy mismatch')
            hits = re.findall(r'shale-ready-kv n=2\d{5} resume=(\d+)', trace()[start_log:])
            if not hits or int(hits[0]) < 224000:
                raise RuntimeError(f'branch reread on pair {i}: {hits}')
