#!/usr/bin/env python3
"""Real-text prefill/decode against a running Strata server, at several context depths.

The point of this instrument: a synthetic word list (tools/ab_engine.py:long_prompt, what the published
numbers use) and a real coding-agent conversation are not the same workload.  This one sends real English
prose and real source code, taken from the repository, at depths a session actually reaches, and reads the
engine's own timings back.  Every rep uses a *different* slice of the corpus, so the conversation cache never
serves the prompt and each cell is a cold prefill.

    python3 bench/realtext_depth.py --depths 8192,19050,34000 --reps 3

Writes a markdown table on stdout and, with --out, the same rows as JSON.
Standard library only, like tools/strata_bench.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from realtext_probe import THINK_OFF  # noqa: E402  (the same greedy arm)

from realtext_probe import build_body, request, summarize  # noqa: E402

CHARS_PER_TOKEN = 3.6          # English prose through this tokenizer, measured in the field notes


def corpus(root: pathlib.Path) -> str:
    """Real text: the project's own prose docs plus its C++/HIP sources (code, not word lists)."""
    parts = []
    for name in ("docs/DETAILS.md", "docs/AMD_HIP.md", "docs/BATCHING.md", "docs/INSTALL.md"):
        p = root / name
        if p.is_file():
            parts.append(p.read_text(errors="replace"))
    for pattern in ("src/prefill/*.cu", "src/kernels/cuda/*.cu", "src/core/*.cpp"):
        for p in sorted(root.glob(pattern))[:6]:
            parts.append(p.read_text(errors="replace"))
    return "\n\n".join(parts)


def slice_for(text: str, tokens: int, rep: int) -> str:
    """A slice of about `tokens` tokens, at a different offset per rep so no rep reuses another's prefix."""
    n = int(tokens * CHARS_PER_TOKEN)
    span = max(1, len(text) - n - 1)
    start = (rep * 7919) % span          # a prime stride: the slices share almost no prefix
    return text[start:start + n]


# The trailing question of `--mode prefix`: identical at every depth, so the only thing that changes between
# cells is how much context sits in front of it.  That is what isolates the *depth* decay of decode from the
# content difference a cold slice per depth would introduce (which is a real confound: the field notes' depth
# curve was built on different documents at every depth).
TAIL = "\n\nIn two paragraphs: what is this text about, and which of its claims would you check first?\n"


def stat(values: list) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "median": round(statistics.median(vals), 1),
            "min": round(min(vals), 1), "max": round(max(vals), 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--key", default="bench-local-key")
    ap.add_argument("--root", default="/root/Strata", help="the checkout the corpus is taken from")
    ap.add_argument("--depths", default="8192,19050,34000", help="target prompt sizes in tokens")
    ap.add_argument("--mode", choices=("cold", "prefix"), default="cold",
                    help="cold: a different slice per depth and rep (prefill); "
                         "prefix: the same tail question behind a longer prefix (decode's depth decay)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1,
                    help="unrecorded cells per depth first: the first cell after a start or after a long idle "
                         "reads 10-30%% low (measured: the same 200-token probe read 60.0 right after a start "
                         "and 65.8/65.9/65.8/65.4/65.9 warm)")
    ap.add_argument("--max-tokens", type=int, default=200, help="decode sample per cell (quote from >=128)")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--out", help="write the rows as JSON here")
    a = ap.parse_args()

    text = corpus(pathlib.Path(a.root))
    if len(text) < 40000:
        print(f"corpus is only {len(text)} chars: pass --root with the checkout in it", file=sys.stderr)
        return 2
    rows = []
    for depth in [int(x) for x in a.depths.split(",") if x.strip()]:
        for rep in range(-a.warmup, a.reps):
            prompt = slice_for(text, depth, max(rep, 0)) if a.mode == "cold" else \
                slice_for(text, depth, 0) + TAIL
            out = request(a.url, a.key, build_body([{"role": "user", "content": prompt}],
                                                   a.max_tokens, a.temperature, a.top_p, a.thinking))
            s = summarize(out)
            s.update({"depth_target": depth, "rep": rep})
            if rep < 0:
                print(f"  warm-up depth {depth}: decode {s['predicted_per_second']} tok/s "
                      f"(discarded)", file=sys.stderr)
                continue
            rows.append(s)
            print(f"  depth {depth:>6} rep {rep}: prompt {s['prompt_tokens']} tok "
                  f"cache {s['cache_n']} read {s['prompt_n']} -> {s['prompt_per_second']} tok/s | "
                  f"decode {s['predicted_per_second']} tok/s, drafts {s['draft_n_accepted']}/{s['draft_n']} "
                  f"({s['accept_pct']}%)", file=sys.stderr)

    print("\n| depth (target tok) | prompt tok (median) | cache_n | prompt tok/s (median) | "
          "decode tok/s (median) | accept % (median) |")
    print("|---|---|---|---|---|---|")
    for depth in [int(x) for x in a.depths.split(",") if x.strip()]:
        group = [r for r in rows if r["depth_target"] == depth]
        pt = stat([r["prompt_tokens"] for r in group])
        cn = stat([r["cache_n"] for r in group])
        pp = stat([r["prompt_per_second"] for r in group])
        dc = stat([r["predicted_per_second"] for r in group])
        ac = stat([r["accept_pct"] for r in group])
        print(f"| {depth} | {pt.get('median')} | {cn.get('median')} | {pp.get('median')} | "
              f"{dc.get('median')} | {ac.get('median')} |")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "args": vars(a)}, f, indent=1)
        print(f"\nwrote {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
