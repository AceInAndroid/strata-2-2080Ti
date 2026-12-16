"""Compare dev27b stress logs with a frozen baseline. Do not print client data."""
import json
import statistics
import sys
from pathlib import Path


def collect(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if [r["label"] for r in rows[:6]] != [str(n) for n in (127, 128, 129, 256, 512, 1024)] or not all(r["ok"] for r in rows[:6]):
        raise ValueError(f"{path.name} failed boundary checks")
    pairs = rows[6:]
    if len(pairs) != 100 or sum(r["cancel"] for r in pairs) != 20 or not all(r["cancel"] or r["overlap"] for r in pairs):
        raise ValueError(f"{path.name} incomplete concurrency coverage")
    sequence = [(r["label"], r["user"], r["cancel"], r["x"]["expected"], r["y"]["expected"]) for r in pairs]
    responses = [r[k] for r in pairs for k in ("x", "y")]
    exact = sorted(r["ttft"] * 1000 for r in responses if r["ok"])
    own = [r["expected"] in r["raw"] for r in responses]
    leaks = sum(r[k]["expected"] in r[j]["raw"] for r in pairs for k, j in (("x", "y"), ("y", "x")))
    metrics = dict(exact=len(exact), own=sum(own), leaks=leaks,
                   p50_ms=round(statistics.median(exact), 2) if exact else None,
                   p95_ms=round(exact[(95 * len(exact) - 1) // 100], 2) if exact else None)
    return sequence, responses, metrics


def main(paths):
    sequence, baseline, _ = collect(paths[0])
    for path in paths:
        order, responses, metrics = collect(path)
        if sequence != order:
            raise ValueError(f"{path.name} different client schedule or prompts")
        metrics["identical"] = sum(a["raw"] == b["raw"] for a, b in zip(baseline, responses))
        metrics["lost_exact"] = sum(a["ok"] and not b["ok"] for a, b in zip(baseline, responses))
        print(path.name, json.dumps(metrics))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("usage: compare_dev27b.py BASE-stress.json RUN-stress.json ...")
    main([Path(arg) for arg in sys.argv[1:]])
