"""Run two tool-driven SQL repairs against an OpenAI-compatible chat endpoint."""
import json
import sqlite3
import time
from contextlib import closing

SCHEMA = 'CREATE TABLE orders(id INTEGER PRIMARY KEY, buyer TEXT, cents INTEGER, status TEXT);'
CASES = [
    ('totals', 'Return buyer, total paid cents for each buyer with paid orders, descending by total then ascending by buyer. Count duplicate amounts.',
     'SELECT buyer,SUM(DISTINCT cents) FROM orders GROUP BY buyer ORDER BY 2 DESC',
     [[('a', 40), ('b', 30)], [('c', 15), ('d', 15)], []]),
    ('latest', 'Return buyer, id, cents of the highest id paid order per buyer, sorted by buyer ascending. Ignore nonpaid orders.',
     'SELECT buyer,MAX(id),MAX(cents) FROM orders GROUP BY buyer',
     [[('a', 3, 20), ('b', 2, 30)], [('c', 9, 5), ('d', 7, 15)], []]),
]
DATA = [
    [(1,'a',20,'paid'), (2,'b',30,'paid'), (3,'a',20,'paid'), (4,'b',80,'void')],
    [(9,'c',5,'paid'), (7,'d',15,'paid'), (6,'c',10,'paid'), (8,'z',99,'open')],
    [(1,'x',10,'void')],
]


def check(path, case, index):
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute(SCHEMA)
        db.executemany('INSERT INTO orders VALUES (?,?,?,?)', DATA[index])
        db.execute('PRAGMA query_only=ON')
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
        db.set_progress_handler(lambda: 1, 50000)
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        db.set_authorizer(lambda action, *args: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
        try:
            rows = db.execute(path.read_text(encoding='utf8')).fetchmany(10)
        except sqlite3.Error as error:
            return dict(passed=False, error=str(error))
        expected = case[3][index]
        return dict(passed=rows == expected, actual=rows, expected=expected)


def tool(name, description, **properties):
    schema = dict(type='object', properties=properties, required=list(properties), additionalProperties=False)
    return dict(type='function', function=dict(name=name, description=description, parameters=schema))


TOOLS = [tool('read_project', 'Read schema and report.sql'),
         tool('write_report', 'Replace report.sql with a single SQLite query', sql=dict(type='string')),
         tool('run_tests', 'Run public test using current file')]


def screen(folder, result, index):
    import base64
    import os
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new('RGB', (940, 330), '#131d2b')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('consola.ttf' if os.name == 'nt' else 'DejaVuSansMono.ttf', 26)
    lines = ['SQLite Report  /  Public test', 'PASS' if result['passed'] else 'FAIL',
             'Expected  ' + str(result.get('expected')), 'Actual    ' + str(result.get('actual')),
             str(result.get('error', ''))]
    for y, line in enumerate(lines):
        draw.text((28, 26 + 58*y), line, fill='#e3f1ff' if y != 1 else '#ffc468', font=font)
    path = folder / f'test-{index}.png'
    image.save(path)
    return dict(type='image_url', image_url=dict(url='data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()))


def run(client, url, model, root, case, *, visual=False, final_json=False):
    folder = root / case[0]
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / 'report.sql'
    path.write_text(case[2], encoding='utf8')
    assert not check(path, case, 0)['passed']
    prompt = ('Fix report.sql. Read the project, run the failing test first, then edit and rerun. '
              'Use one tool at a time. After passing, summarize the fix. ' + case[1])
    if visual:
        prompt = ('Fix report.sql. Read the project and run the test before editing. Test output is provided '
                  'as an image after each test. Use one tool at a time. After editing, rerun the test. '
                  'If it passes, reply only with JSON containing the key rows and the actual rows from the '
                  'last image as an array of arrays. ' + case[1])
    messages = [dict(role='user', content=prompt)]
    start = time.monotonic()
    trace = []
    tokens = 0
    thinking = False
    finished = False
    ids = set()
    for turn in range(10):
        body = dict(model=model, temperature=0, max_tokens=768, tools=TOOLS, messages=messages,
                    stream=False, chat_template_kwargs=dict(enable_thinking=False), reasoning_effort='none')
        # Keep tool turns unconstrained. Only the verified final screenshot needs JSON.
        if visual and final_json and trace and trace[-1] == ('run_tests', True):
            body['response_format'] = {'type': 'json_object'}
        response = client.post(url + '/v1/chat/completions', json=body, timeout=90)
        response.raise_for_status()
        data = response.json()
        tokens += data['usage']['completion_tokens']
        choice = data['choices'][0]
        msg = choice['message']
        messages.append(msg)
        thinking |= bool(msg.get('reasoning_content')) or '<think>' in (msg.get('content') or '')
        calls = msg.get('tool_calls') or []
        if not calls:
            finished = choice['finish_reason'] == 'stop' and bool(msg.get('content'))
            break
        if len(calls) != 1 or choice['finish_reason'] != 'tool_calls':
            break
        call = calls[0]
        if not call.get('id') or call['id'] in ids:
            break
        ids.add(call['id'])
        name = call['function']['name']
        args = json.loads(call['function']['arguments'])
        if name == 'read_project' and args == {}:
            result = dict(schema=SCHEMA, sql=path.read_text(encoding='utf8'))
        elif name == 'run_tests' and args == {}:
            result = check(path, case, 0)
        elif name == 'write_report' and set(args) == {'sql'} and isinstance(args['sql'], str):
            path.write_text(args['sql'], encoding='utf8')
            result = dict(saved=True)
        else:
            break
        trace.append((name, result.get('passed')))
        if visual and name == 'run_tests':
            messages.append(dict(role='tool', tool_call_id=call['id'], content='See attached image'))
            messages.append(dict(role='user', content=[dict(type='text', text='Test output'), screen(folder, result, turn)]))
        else:
            messages.append(dict(role='tool', tool_call_id=call['id'], content=json.dumps(result, default=str)[:2048]))
    (folder / 'history.json').write_text(json.dumps(messages, indent=2), encoding='utf8')
    tests = [check(path, case, i)['passed'] for i in range(len(DATA))]
    writes = [i for i, item in enumerate(trace) if item[0] == 'write_report']
    flow = bool(writes and ('read_project', None) in trace[:writes[0]] and
                ('run_tests', False) in trace[:writes[0]] and ('run_tests', True) in trace[writes[-1]+1:])
    matches = None
    if visual:
        try:
            matches = finished and json.loads(msg['content']) == {'rows': [list(row) for row in case[3][0]]}
        except ValueError:
            matches = False
    return dict(task=case[0], json_matches=matches, trace=trace, tests=tests, finished=finished, thinking=thinking,
                passed=matches is not False and finished and flow and all(tests) and not thinking, tokens=tokens,
                seconds=round(time.monotonic()-start, 3))


if __name__ == '__main__':
    import argparse
    import getpass
    from pathlib import Path
    import requests

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('output', type=Path, help='New folder for generated files and transcripts')
    parser.add_argument('--url', default='http://127.0.0.1:8088')
    parser.add_argument('--visual', action='store_true', help='Provide SQLite output as PNG only (requires Pillow)')
    parser.add_argument('--final-json', action='store_true', help='Request JSON mode on the final screenshot turn')
    options = parser.parse_args()
    if options.final_json and not options.visual:
        parser.error('--final-json requires --visual')
    options.output.mkdir(parents=True, exist_ok=False)
    with requests.Session() as session:
        session.trust_env = False
        session.headers['Authorization'] = 'Bearer ' + getpass.getpass('API key: ')
        results = [run(session, options.url.rstrip('/'), options.model, options.output, case, visual=options.visual, final_json=options.final_json) for case in CASES]
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if all(row['passed'] for row in results) else 1)
