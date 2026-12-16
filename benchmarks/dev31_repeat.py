"""Check dev31b repeated-document traces without reading prompts or API configuration."""
import json
import statistics
import sys
from pathlib import Path


def summarize(rows):
    if len(rows) < 3 or len({r['sha'] for r in rows}) != 1:
        raise ValueError('Expected at least three passes over the same document')
    delays = []
    followups = []
    for index, row in enumerate(rows, 1):
        if row['finish'] != 'stop' or row['grade'] not in ('strict', 'fenced') or row['n'] != 261632:
            raise ValueError(f'Retrieval failed in pass {index}')
        read = 0
        for reused, count, ms in row['chunks']:
            if int(reused) != read or int(count) <= 0 or int(ms) <= 0:
                raise ValueError(f'Unexpected prompt reuse or discontinuity in pass {index}')
            read += int(count)
        if read != row['n']:
            raise ValueError(f'Incomplete input accounting in pass {index}')
        pairs = row['pairs']
        if len(pairs) != 5 or any(len(pair) != 2 for pair in pairs):
            raise ValueError('Expected five pairs per pass')
        if not all(r['ok'] and r['ms'] > 0 for pair in pairs for r in pair):
            raise ValueError(f'Invalid short response in pass {index}')
        delays.append(row['ttft'])
        followups.extend(r['ms'] for pair in pairs[1:] for r in pair)
        print(index, row['grade'], round(row['ttft'], 3), [r['ms'] for r in pairs[0]], row['refills'])
    return dict(strict=sum(r['grade'] == 'strict' for r in rows), passes=len(rows),
                median_s=round(statistics.median(delays), 3),
                spread_pct=round(100 * (max(delays) / min(delays) - 1), 2),
                later_median_ms=round(statistics.median(followups), 2), later_max_ms=max(followups))


if __name__ == '__main__':
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text(encoding='utf8')))))
