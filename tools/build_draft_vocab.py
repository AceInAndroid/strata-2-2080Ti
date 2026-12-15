#!/usr/bin/env python3
"""Build an int32 draft-vocabulary subset for strata-poly --draft-vocab-file.

Generates a compact bilingual (EN + ZH + code) draft vocabulary such as
`qwen4-draft-131072-enzh.bin`, avoiding the -26.4 tok/s Chinese truncation
penalty observed with 98K English-only draft vocabularies while keeping the
MTP draft head compact in VRAM.

Default corpus: this repository's docs/, engine/{src,include}/, tools/, and
terminal/tools/. Pass additional directories or text files via --corpus.

Examples:
  python3 tools/build_draft_vocab.py \\
    --k 131072 --mode cjk-hybrid \\
    --tokenizer /path/to/qwen4/tokenizer \\
    --out /path/to/qwen4-draft-131072-enzh.bin

  python3 tools/build_draft_vocab.py \\
    --k 98304 --mode freq \\
    --tokenizer /path/to/qwen4/tokenizer \\
    --corpus /path/to/docs /path/to/code \\
    --out /path/to/draft-vocab-98304.bin
"""
import argparse
import collections
import glob
import json
import pathlib
import re
import struct
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_tokenizer(tok_dir: str):
    """Reuse PolyStrata's reference tokenizer (no transformers dependency)."""
    tools_dir = REPO_ROOT / 'terminal' / 'tools'
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import strata_tokenizer as ST
    return ST.Tokenizer.from_dir(tok_dir)


def read_corpus(roots, max_mb: float) -> str:
    budget = int(max_mb * 1_000_000)
    chunks = []
    for root in roots:
        root = pathlib.Path(root)
        if not root.exists():
            continue
        files = [root] if root.is_file() else [p for p in root.rglob('*') if p.is_file()]
        for f in files:
            if f.suffix.lower() not in ('.md', '.txt', '.py', '.cpp', '.cu', '.cuh', '.hpp', '.h'):
                continue
            try:
                s = f.read_text(encoding='utf-8', errors='ignore')
            except Exception:
                continue
            if not s:
                continue
            take = min(len(s), budget)
            chunks.append(s[:take])
            budget -= take
            if budget <= 0:
                return '\n'.join(chunks)
    return '\n'.join(chunks)


def cjk_ids(tok):
    out = set()
    for i in range(len(tok.tokens)):
        try:
            s = tok.decode([i])
        except Exception:
            continue
        if re.search(r'[\u3400-\u9fff]', s):
            out.add(i)
    return out


def coverage(ids, top):
    n = len(ids)
    return (sum(1 for i in ids if i in top) / n, sum(1 for i in ids if i not in top)) if n else (1.0, 0)


def main():
    default_corpus = [
        str(REPO_ROOT / 'docs'),
        str(REPO_ROOT / 'engine' / 'src'),
        str(REPO_ROOT / 'engine' / 'include'),
        str(REPO_ROOT / 'tools'),
        str(REPO_ROOT / 'terminal' / 'tools'),
    ]
    ap = argparse.ArgumentParser(
        description='Build an int32 draft-vocabulary subset for strata-poly --draft-vocab-file.'
    )
    ap.add_argument('--k', type=int, default=131072, help='Number of draft vocabulary rows (default: 131072)')
    ap.add_argument('--out', required=True, help='Output binary path (e.g. /path/to/qwen4-draft-131072-enzh.bin)')
    ap.add_argument('--tokenizer', required=True, help='Path to tokenizer directory containing vocab.json/merges.txt')
    ap.add_argument('--corpus', nargs='*', default=default_corpus, help='Training corpus files or directories')
    ap.add_argument('--max-mb', type=float, default=32.0, help='Maximum corpus budget in MB (default: 32.0)')
    ap.add_argument(
        '--mode',
        choices=('freq', 'cjk-hybrid'),
        default='cjk-hybrid',
        help='Selection mode: cjk-hybrid (recommended EN+ZH bilingual) or freq',
    )
    ap.add_argument('--outs-dir', default=None, help='Optional directory of extra *.txt model outputs to mix in')
    ap.add_argument('--val', nargs='*', default=None, help='Optional validation text files/dirs')
    ap.add_argument('--no-outs', action='store_true', help='Ignore --outs-dir even if specified')
    ap.add_argument('--report', default=None, help='Optional path to write JSON coverage report')
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    text = read_corpus(a.corpus, a.max_mb)

    outs = sorted(glob.glob(str(pathlib.Path(a.outs_dir) / '*.txt'))) if (a.outs_dir and not a.no_outs) else []
    if outs:
        held = set(outs[::3]) if a.val is None else set()
        text += '\n' + '\n'.join(
            pathlib.Path(f).read_text(encoding='utf-8', errors='ignore')
            for f in outs if f not in held
        )

    train_ids = tok.encode(text)
    cnt = collections.Counter(train_ids)

    if a.val:
        vr = []
        for p in a.val:
            p = pathlib.Path(p)
            fs = [p] if p.is_file() else [x for x in p.rglob('*') if x.is_file() and x.suffix == '.txt']
            vr += [x.read_text(encoding='utf-8', errors='ignore') for x in fs]
        val_text = '\n'.join(vr)
    elif outs:
        val_text = '\n'.join(pathlib.Path(f).read_text(encoding='utf-8', errors='ignore') for f in outs[::3])
    else:
        val_text = ''
    val_ids = tok.encode(val_text) if val_text else []

    if a.mode == 'cjk-hybrid':
        cj = cjk_ids(tok)
        ordered = sorted(cj, key=lambda i: -cnt[i])
        seen = set(ordered)
        ordered += sorted((i for i in cnt if i not in seen), key=lambda i: -cnt[i])
        top_ids = ordered[:a.k]
    else:
        top_ids = [i for i, _ in cnt.most_common(a.k)]

    # If unique corpus/CJK tokens are fewer than K, backfill in ascending base-ID order
    # (in Qwen4, [0..95k) covers English/code/bytes) so the draft table has exactly K rows.
    if len(top_ids) < a.k:
        have = set(top_ids)
        top_ids += [i for i in range(len(tok.tokens)) if i not in have][:a.k - len(top_ids)]

    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        f.write(struct.pack('<%di' % len(top_ids), *top_ids))

    cov, miss = coverage(val_ids, set(top_ids))
    rep = {
        'k': len(top_ids),
        'mode': a.mode,
        'corpus_chars': len(text),
        'train_tokens': len(train_ids),
        'train_unique': len(cnt),
        'val_tokens': len(val_ids),
        'val_unique': len(set(val_ids)),
        'val_coverage': round(cov, 6),
        'val_missing_occurrences': miss,
        'out': str(out_path),
    }
    print(json.dumps(rep, indent=2))
    if a.report:
        pathlib.Path(a.report).write_text(json.dumps(rep, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
