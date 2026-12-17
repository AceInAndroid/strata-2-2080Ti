"""Compare paired low-reuse runs. Pass the two paths without -burstN.json."""
import json
from pathlib import Path
from statistics import median
import sys


def load(prefix):
    rows = {}
    runs = []
    for index in range(3):
        data = json.loads(Path(f'{prefix}-burst{index}.json').read_text(encoding='utf8'))
        runs.append(data['stats'])
        for group in data['groups']:
            for row in group:
                key = row['expected']
                if key in rows or not row['transport']:
                    raise ValueError(f'Duplicate or failed request {key}')
                rows[key] = row
    if len(rows) != 300:
        raise ValueError('Incomplete run')
    print({k: median(run[k] for run in runs) for k in ('p50', 'p95', 'valid_tps')})
    print('exact', sum(r['ok'] for r in rows.values()),
          'whitespace only', sum(r['raw'] != k and r['raw'].strip() == k for k, r in rows.items()),
          'length', sum(r['finish'] == 'length' for r in rows.values()),
          'foreign markers', sum(any(k != other and other in r['raw'] for other in rows) for k, r in rows.items()))
    return rows


def compare(base, candidate):
    a, b = load(base), load(candidate)
    if a.keys() != b.keys():
        raise ValueError('Mismatched request sets')
    changed = [k for k in a if any(a[k][f] != b[k][f] for f in ('raw', 'finish', 'reasoning'))]
    lost = [k for k in a if a[k]['ok'] and not b[k]['ok']]
    print('changed', changed, 'lost', lost)
    return bool(changed)


if __name__ == '__main__':
    sys.exit(compare(*sys.argv[1:]))
