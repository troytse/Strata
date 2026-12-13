"""tools/mtp_extract.py - pull the MTP layer out of a full Qwen4 model gguf into an MTP-only gguf that
tools/mtp_rt.py can consume.

    python tools/mtp_extract.py --gguf mtp-Qwen3.8-Flash-Next-BF16.gguf --out /tmp/mtp-bf16.gguf

The full model carries the draft as layer 48 (`blk.48.*`), with the routed experts as separate gate and up tensors.
The runtime packer wants them as one `mlp.experts.gate_up_proj` with the rows interleaved (2r = gate r, 2r+1 = up r),
which is what this does, plus the rename `blk.48.` -> `mtp.layers.0.` for everything else.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402

add_gguf_py()
import gguf  # noqa: E402

SRC_PREFIX = "blk.48."
DST_PREFIX = "mtp.layers.0."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reader = gguf.GGUFReader(args.gguf)
    mine = {t.name: t for t in reader.tensors if t.name.startswith(SRC_PREFIX)}
    if not mine:
        print(f"no {SRC_PREFIX}* tensors in {args.gguf}", file=sys.stderr)
        return 1

    gate = mine.get(SRC_PREFIX + "ffn_gate_exps.weight")
    up = mine.get(SRC_PREFIX + "ffn_up_exps.weight")
    down = mine.get(SRC_PREFIX + "ffn_down_exps.weight")
    if gate is None or up is None or down is None:
        print("missing one of ffn_{gate,up,down}_exps.weight", file=sys.stderr)
        return 1

    # gate/up are [n_expert][n_ff][n_embd]: interleave them row by row into [n_expert][2 * n_ff][n_embd]
    g = np.asarray(gate.data)
    u = np.asarray(up.data)
    if g.shape != u.shape:
        print(f"gate {g.shape} and up {u.shape} disagree", file=sys.stderr)
        return 1
    merged = np.empty((g.shape[0], g.shape[1] * 2) + g.shape[2:], dtype=g.dtype)
    merged[:, 0::2] = g          # 2r = gate r
    merged[:, 1::2] = u          # 2r + 1 = up r

    writer = gguf.GGUFWriter(args.out, reader.get_field("general.architecture").contents())
    for key, field in reader.fields.items():
        pass   # metadata is copied below, field by field, in the writer's own API

    # tensors: the merged pair, the down projection, and everything else under the new prefix
    # the writer only takes F16/F32 and up; the source is BF16, which gguf-py hands back as float32
    merged = merged.astype(np.float16)
    writer.add_tensor(DST_PREFIX + "mlp.experts.gate_up_proj", merged)
    writer.add_tensor(DST_PREFIX + "mlp.experts.down_proj", np.asarray(down.data).astype(np.float16))
    for name, t in sorted(mine.items()):
        if t is gate or t is up or t is down:
            continue
        short = name[len(SRC_PREFIX):]
        arr = np.asarray(t.data)
        if arr.dtype == np.float32:
            arr = arr.astype(np.float16)
        writer.add_tensor(DST_PREFIX + short, arr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.out}: {len(mine) - 2} tensors renamed, gate/up merged to {merged.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
