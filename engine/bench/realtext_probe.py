#!/usr/bin/env python3
"""One real-text request against a running Strata server, with the engine's own timings.

This is the smallest instrument of the real-text line (docs/ROCMFP4-STRATA-FINDINGS.md): it sends one
request over the same OpenAI API a client uses and prints what the engine reports - prompt/decode rate,
how much of the prompt the conversation cache held, and how many speculative drafts were offered and
accepted.  Everything else here (bench/realtext_session.py) is built on it.

    python3 bench/realtext_probe.py --prompt "..." --max-tokens 200
    python3 bench/realtext_probe.py --prompt-file p.txt --thinking --temperature 0.3 --top-p 0.9

Standard library only, like tools/strata_bench.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

THINK_OFF = {"enable_thinking": False}


def build_body(messages: list[dict], max_tokens: int, temperature: float, top_p: float,
               thinking: bool) -> dict:
    """greedy is temperature 0 and top_p 1; anything else is the 'production sampling' arm."""
    return {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)}}


def request(url: str, key: str, body: dict, timeout: float = 3600.0) -> dict:
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    out["_wall_s"] = round(time.perf_counter() - t0, 3)
    return out


def summarize(out: dict) -> dict:
    t = out.get("timings") or {}
    usage = out.get("usage") or {}
    draft_n, accepted = t.get("draft_n"), t.get("draft_n_accepted")
    return {
        "wall_s": out["_wall_s"],
        "finish": (out.get("choices") or [{}])[0].get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": usage.get("completion_tokens_details", {}).get("reasoning_tokens"),
        "cache_n": t.get("cache_n"),
        "prompt_n": t.get("prompt_n"),
        "prompt_ms": t.get("prompt_ms"),
        "prompt_per_second": t.get("prompt_per_second"),
        "predicted_n": t.get("predicted_n"),
        "predicted_ms": t.get("predicted_ms"),
        "predicted_per_second": t.get("predicted_per_second"),
        "draft_n": draft_n,
        "draft_n_accepted": accepted,
        "accept_pct": (round(100.0 * accepted / draft_n, 1)
                       if draft_n is not None and accepted is not None and draft_n else None),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--key", default="bench-local-key")
    ap.add_argument("--prompt", help="the user message")
    ap.add_argument("--prompt-file", help="read the user message from this file instead")
    ap.add_argument("--system", help="an optional system message")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--thinking", action="store_true", help="leave thinking on (default: off)")
    ap.add_argument("--show-answer", action="store_true", help="print the first 400 characters too")
    a = ap.parse_args()

    if a.prompt_file:
        with open(a.prompt_file, "r", encoding="utf-8") as f:
            user = f.read()
    elif a.prompt:
        user = a.prompt
    else:
        ap.error("--prompt or --prompt-file is required")

    messages = ([{"role": "system", "content": a.system}] if a.system else []) + \
               [{"role": "user", "content": user}]
    out = request(a.url, a.key, build_body(messages, a.max_tokens, a.temperature, a.top_p, a.thinking))
    s = summarize(out)
    print(json.dumps(s, indent=1))
    if a.show_answer:
        msg = (out.get("choices") or [{}])[0].get("message") or {}
        print("--- answer ---")
        print((msg.get("content") or "")[:400])
    return 0


if __name__ == "__main__":
    sys.exit(main())
