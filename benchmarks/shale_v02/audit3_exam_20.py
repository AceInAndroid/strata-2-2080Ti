#!/usr/bin/env python3
"""Audit 3: 20-Item Objective Capability Exam (10 Python unit-tested coding + 10 exact math/logic)
comparing baseline fallback vs Full Shale v0.2 (temp=0), plus 5-item sampling test (temp=0.7, top_p=0.9).
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "terminal"))
from serve.server import load_tokenizer
from serve.frontend import ChatTemplate

SCRATCH = Path(os.environ.get("SHALE_AUDIT_OUT", "./shale_audit_out"))
SCRATCH.mkdir(parents=True, exist_ok=True)
TOK_DIR = Path(os.environ.get("TOKENIZER_DIR", "./tokenizer"))
MODEL = os.environ.get("MODEL_PATH", "/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf")
DRAFT_VOCAB = os.environ.get("DRAFT_VOCAB", "")
MTP_SIDECAR = os.environ.get("MTP_SIDECAR", "")
SHALE_BIN = os.environ.get("SHALE_BIN", str(REPO_ROOT / "build-shale-sm75" / "strata-poly"))
BASELINE_BIN = os.environ.get("BASELINE_BIN", SHALE_BIN)

BASE_ARGS = [
    "--model", MODEL,
    "--kv", "q8_0",
    "--kv-resident", "32768",
    "--max-context", "524288",
    "--prompt-batch", "2048",
    "--lookup", "3",
    "--window", "8",
    "--vram-pool",
    "--expert-swaps", "0",
    "--cpu-share", "0",
    "--temperature", "0",
    "--seed", "0",
    "--eos-ids", "248046,248044",
    "--serve",
] + (["--draft-vocab-file", DRAFT_VOCAB] if DRAFT_VOCAB else [])

CODING_TASKS = [
    {
        "id": "C01_dijkstra",
        "prompt": "Write a Python function `dijkstra(n, edges, src)` that returns a list of length `n` containing the shortest path distance from `src` to each node `0..n-1` in a directed graph with non-negative weights (`edges` is a list of `(u, v, w)` tuples). Use `-1` for unreachable nodes. Output ONLY a Python code block.",
        "tests": """
assert dijkstra(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0) == [0, 3, 1, 4]
assert dijkstra(3, [(0,1,5)], 0) == [0, 5, -1]
assert dijkstra(1, [], 0) == [0]
assert dijkstra(4, [(0,1,10),(0,1,2),(1,2,3),(2,3,4)], 0) == [0, 2, 5, 9]
""",
    },
    {
        "id": "C02_lru_cache",
        "prompt": "Implement a Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns `-1` if missing) and `put(key: int, value: int) -> None` in O(1) time. Output ONLY a Python code block.",
        "tests": """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(4, 40)
assert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40
c.put(3, 300)
assert c.get(3) == 300
""",
    },
    {
        "id": "C03_edit_distance",
        "prompt": "Write a Python function `edit_distance(a: str, b: str) -> int` returning the minimum Levenshtein edit distance (insert, delete, replace a character) between strings `a` and `b`. Output ONLY a Python code block.",
        "tests": """
assert edit_distance("kitten", "sitting") == 3
assert edit_distance("horse", "ros") == 3
assert edit_distance("", "abc") == 3
assert edit_distance("same", "same") == 0
assert edit_distance("intention", "execution") == 5
""",
    },
    {
        "id": "C04_lis_length",
        "prompt": "Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence in O(n log n) time. Output ONLY a Python code block.",
        "tests": """
assert lis_length([10,9,2,5,3,7,101,18]) == 4
assert lis_length([0,1,0,3,2,3]) == 4
assert lis_length([7,7,7,7]) == 1
assert lis_length([]) == 0
assert lis_length(list(range(2000))) == 2000
""",
    },
    {
        "id": "C05_eval_expr",
        "prompt": "Write a Python function `eval_expr(s: str) -> int` that evaluates a valid arithmetic string containing non-negative integers, spaces, `+`, `-`, `*`, `/` (integer division truncating toward zero, e.g. `-7 / 2 == -3`), and parentheses `(` `)`. Do not use `eval()`. Output ONLY a Python code block.",
        "tests": """
assert eval_expr("3 + 2 * 2") == 7
assert eval_expr(" (1 + (4+5+2)-3) + (6+8) ") == 23
assert eval_expr("2*(5+5*2)/3+(6/2+8)") == 21
assert eval_expr("14 - 3 * 5 / 2") == 7
assert eval_expr("(0 - 7) / 2") == -3
""",
    },
    {
        "id": "C06_topo_order",
        "prompt": "Write a Python function `topo_order(n: int, edges: list[tuple[int, int]]) -> list[int]` for a directed graph with nodes `0..n-1` and directed edges `(u, v)` meaning `u` must precede `v`. Return a valid topological ordering of all `n` nodes, or `[]` if the graph contains a cycle. Output ONLY a Python code block.",
        "tests": """
def valid_topo(n, edges, res):
    if len(res) != n or set(res) != set(range(n)): return False
    pos = {v: i for i, v in enumerate(res)}
    return all(pos[u] < pos[v] for u, v in edges)
e1 = [(0,1),(0,2),(1,3),(2,3)]
assert valid_topo(4, e1, topo_order(4, e1))
assert topo_order(3, [(0,1),(1,2),(2,0)]) == []
assert valid_topo(5, [(2,0),(4,2),(3,1)], topo_order(5, [(2,0),(4,2),(3,1)]))
""",
    },
    {
        "id": "C07_merge_intervals",
        "prompt": "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping closed intervals `[start, end]` and returns the merged list sorted by start. Output ONLY a Python code block.",
        "tests": """
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[5,6],[1,2],[2,5]]) == [[1,6]]
assert merge_intervals([]) == []
""",
    },
    {
        "id": "C08_trap_water",
        "prompt": "Write a Python function `trap_water(heights: list[int]) -> int` that computes how much rainwater can be trapped between bars of given non-negative integer heights in O(n) time. Output ONLY a Python code block.",
        "tests": """
assert trap_water([0,1,0,2,1,0,1,3,2,1,2,1]) == 6
assert trap_water([4,2,0,3,2,5]) == 9
assert trap_water([]) == 0
assert trap_water([1,2,3,4]) == 0
""",
    },
    {
        "id": "C09_median_sorted",
        "prompt": "Write a Python function `find_median_sorted(a: list[int], b: list[int]) -> float` that returns the median of two sorted integer arrays `a` and `b` (at least one non-empty). Output ONLY a Python code block.",
        "tests": """
assert abs(find_median_sorted([1,3], [2]) - 2.0) < 1e-9
assert abs(find_median_sorted([1,2], [3,4]) - 2.5) < 1e-9
assert abs(find_median_sorted([], [1]) - 1.0) < 1e-9
assert abs(find_median_sorted([0,0], [0,0]) - 0.0) < 1e-9
assert abs(find_median_sorted([1,2,6,8], [3,4,5,7,9]) - 5.0) < 1e-9
""",
    },
    {
        "id": "C10_wildcard_trie",
        "prompt": "Implement a Python class `WildcardTrie` with `insert(word: str) -> None` and `search(pattern: str) -> bool` where `.` in `pattern` matches any single lowercase letter. Output ONLY a Python code block.",
        "tests": """
t = WildcardTrie()
for w in ["bad", "dad", "mad", "pad"]: t.insert(w)
assert not t.search("b")
assert t.search("bad")
assert t.search(".ad")
assert t.search("b..")
assert not t.search("b...")
assert not t.search("cad")
""",
    },
]

MATH_TASKS = [
    ("M01_modexp", "Compute the remainder when 7^2025 is divided by 13. Show concise steps, then write the final integer on the last line as `FINAL_ANSWER: <integer>`.", 8),
    ("M02_stars_bars", "How many ways can 10 identical balls be distributed into 4 distinct boxes such that every box contains at least 1 ball? Show concise steps, then write `FINAL_ANSWER: <integer>` on the last line.", 84),
    ("M03_linear_sys", "Solve the system of equations: 3x + 2y = 29 and 5x - 4y = 19. Compute x^2 + y^2. Show concise steps, then write `FINAL_ANSWER: <integer>` on the last line.", 65),
    ("M04_divisor_sum", "Find the sum of all positive integer divisors of 360 (including 1 and 360). Show concise steps, then write `FINAL_ANSWER: <integer>` on the last line.", 1170),
    ("M05_bin_strings", "How many binary strings of length 8 contain no two consecutive 1s? Show concise steps, then write `FINAL_ANSWER: <integer>` on the last line.", 55),
    ("M06_right_tri", "A right triangle has perimeter 60 and hypotenuse 26. Find its area. Show concise steps, then write `FINAL_ANSWER: <integer>` on the last line.", 120),
    ("M07_crt", "Find the smallest positive integer n such that n ≡ 2 (mod 3), n ≡ 3 (mod 5), and n ≡ 2 (mod 7). Show concise steps, then write `FINAL_ANSWER: <integer>` on the last line.", 23),
    ("M08_prime_dice", "Two fair 6-sided dice are rolled. Let a/b (in lowest terms) be the probability that the sum of the two dice is a prime number. Find a + b. Show concise steps, then write `FINAL_ANSWER: <integer>` on the last line.", 17),
    ("M09_cayley_k5", "How many distinct labeled spanning trees does the complete graph K_5 on 5 vertices have? Show concise steps, then write `FINAL_ANSWER: <integer>` on the last line.", 125),
    ("M10_pipes", "Pipe A alone fills a tank in 12 hours, Pipe B alone fills it in 15 hours, and Drain C alone empties a full tank in 20 hours. Starting from empty, all three are opened together. How many hours does it take to fill the tank? Show concise steps, then write `FINAL_ANSWER: <integer>` on the last line.", 10),
]

def extract_code(text):
    text = text.split("<|im_end|>")[0]
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    if m:
        return m[0]
    return text

def grade_coding(text, tests):
    code = extract_code(text)
    full = code + "\n\n" + tests + "\nprint('PASS_OK')\n"
    try:
        p = subprocess.run([sys.executable, "-c", full], capture_output=True, text=True, timeout=5)
        ok = p.returncode == 0 and "PASS_OK" in p.stdout
        return ok, "" if ok else (p.stderr.strip() or p.stdout.strip())[-300:]
    except Exception as e:
        return False, str(e)

def grade_math(text, expected):
    m = re.findall(r"FINAL_ANSWER\s*:\s*(-?\d+)", text)
    if m:
        val = int(m[-1])
        return val == expected, val
    nums = re.findall(r"-?\d+", text)
    if nums:
        val = int(nums[-1])
        return val == expected, val
    return False, None

def run_suite(name, binary, extra_args, env_overrides, items, tok, tpl, temp=0.0, top_p=1.0, seed=0):
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("STRATA_"):
            del env[k]
    env.update(env_overrides)
    cmd = [binary, *BASE_ARGS, *extra_args]
    print(f"\n>>> Starting --serve for {name} (temp={temp}, top_p={top_p}) ...", flush=True)
    proc = subprocess.Popen(
        cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
    )
    ready = ""
    while True:
        line = proc.stdout.readline()
        if not line:
            proc.kill()
            err = proc.stderr.read()
            raise RuntimeError(f"{name} EOF before READY\n{err[-1200:]}")
        line = line.strip()
        if line.startswith("READY"):
            ready = line
            break

    out_items = []
    for idx, item in enumerate(items):
        rendered = tpl.render([{"role": "user", "content": item["prompt"]}], add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(rendered)
        id_str = ",".join(map(str, ids))
        max_new = 768
        req = f"GEN {max_new} temperature={temp} top_p={top_p} seed={seed + idx} {id_str}\n"
        t0 = time.time()
        proc.stdin.write(req)
        proc.stdin.flush()
        toks = []
        done_line = ""
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{name} EOF on {item['id']}")
            line = line.strip()
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            elif line.startswith("DONE"):
                done_line = line
                break
            elif line.startswith("ERR"):
                raise RuntimeError(f"{name} ERR: {line}")
        dt = time.time() - t0
        # Strip trailing <|im_end|> (248046)
        clean_toks = [t for t in toks if t != 248046]
        text = tok.decode(clean_toks)
        if item["kind"] == "code":
            passed, detail = grade_coding(text, item["tests"])
        else:
            passed, detail = grade_math(text, item["expected"])
        out_items.append({
            "id": item["id"], "kind": item["kind"], "passed": passed, "detail": detail,
            "n_tok": len(toks), "elapsed": round(dt, 2), "done": done_line, "text": text,
        })
        status = "PASS" if passed else f"FAIL ({detail})"
        print(f"    [{idx+1:2d}/{len(items)}] {item['id']:20s}: {status:20s} | {len(toks):3d} tok | {dt:.2f}s", flush=True)

    proc.stdin.close()
    stderr_out = proc.stderr.read()
    proc.wait(timeout=30)
    err_lines = [l for l in stderr_out.splitlines() if "cuda" in l.lower() or "error" in l.lower() or "loaded in" in l]
    return {"items": out_items, "stderr_notes": err_lines[-10:]}

def main():
    tok = load_tokenizer(TOK_DIR)
    tpl = ChatTemplate(TOK_DIR / "chat_template.jinja")
    all_items = []
    for c in CODING_TASKS:
        all_items.append({"id": c["id"], "kind": "code", "prompt": c["prompt"], "tests": c["tests"]})
    for mid, mp, ans in MATH_TASKS:
        all_items.append({"id": mid, "kind": "math", "prompt": mp, "expected": ans})

    # 5-item sampling subset (3 coding + 2 math)
    sample5_ids = {"C01_dijkstra", "C04_lis_length", "C08_trap_water", "M04_divisor_sum", "M07_crt"}
    sample5_items = [it for it in all_items if it["id"] in sample5_ids]

    mtp_args = ["--draft-model", MTP_SIDECAR] if MTP_SIDECAR else []
    res_prod8 = run_suite(
        "Baseline Fallback (Shale OFF, T0, temp=0)", BASELINE_BIN, [],
        {
            "STRATA_PF_I8MMA_TURING": "1", "STRATA_Q8_V70": "1", "STRATA_GDN_MMA_TURING": "0",
            "STRATA_DECODE_GRAPH_SM75": "0", "STRATA_DECODE_KERNELS_SM75": "0",
            "STRATA_DECODE_P3_SM75": "0", "STRATA_LMHEAD_PRUNE_SM75": "0",
            "STRATA_PF_SM75_COMPACT": "0", "STRATA_DECODE_V02_SM75": "0",
        },
        all_items, tok, tpl, temp=0.0, top_p=1.0, seed=0
    )
    shale_env = {
        "STRATA_PF_I8MMA_TURING": "1", "STRATA_Q8_V70": "1", "STRATA_GDN_MMA_TURING": "1",
        "STRATA_DECODE_GRAPH_SM75": "1", "STRATA_DECODE_KERNELS_SM75": "1",
        "STRATA_DECODE_P3_SM75": "1", "STRATA_LMHEAD_PRUNE_SM75": "1",
        "STRATA_PF_SM75_COMPACT": "1", "STRATA_DECODE_V02_SM75": "1",
    }
    res_shale_t0 = run_suite(
        "Full Shale v0.2 (T1, temp=0)", SHALE_BIN, mtp_args,
        shale_env, all_items, tok, tpl, temp=0.0, top_p=1.0, seed=0
    )
    res_shale_samp = run_suite(
        "Full Shale v0.2 Sampling (T1, temp=0.7, top_p=0.9)", SHALE_BIN, mtp_args,
        shale_env, sample5_items, tok, tpl, temp=0.7, top_p=0.9, seed=42
    )

    def summarize(res):
        c_pass = sum(1 for x in res["items"] if x["kind"] == "code" and x["passed"])
        c_tot = sum(1 for x in res["items"] if x["kind"] == "code")
        m_pass = sum(1 for x in res["items"] if x["kind"] == "math" and x["passed"])
        m_tot = sum(1 for x in res["items"] if x["kind"] == "math")
        return {"code": f"{c_pass}/{c_tot}", "math": f"{m_pass}/{m_tot}", "total": f"{c_pass+m_pass}/{c_tot+m_tot}"}

    out = {
        "summary": {
            "prod8_temp0": summarize(res_prod8),
            "shale_temp0": summarize(res_shale_t0),
            "shale_temp07_topp09": summarize(res_shale_samp),
        },
        "prod8_temp0": res_prod8,
        "shale_temp0": res_shale_t0,
        "shale_temp07_topp09": res_shale_samp,
    }
    (SCRATCH / "audit3_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\n=== AUDIT 3 SUMMARY ===", flush=True)
    print(json.dumps(out["summary"], indent=2), flush=True)

if __name__ == "__main__":
    main()
