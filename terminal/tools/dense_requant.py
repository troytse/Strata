#!/usr/bin/env python3
"""Rewrite the pack GGUF with selected tensors re-quantized from the BF16 originals.

Why from BF16 and not from the pack: the pack stores those tensors at Q6_K already, so quantizing them
again to Q4_0 would compound two roundings.  Quantizing from the BF16 shards is one clean rounding.

What it does:
  * every tensor that is NOT in --only is copied byte-for-byte from --src (the pack GGUF);
  * every tensor in --only is read from the BF16 shards, widened to fp32 and quantized to --target;
  * all metadata is copied (arrays tagged as ARRAY + sub-type).

The source files are only ever read; the output is a new file.

Usage:
  dense_requant.py --src PACK.gguf --bf16 BF16_DIR --out NEW.gguf \
      --only attn_qkv,attn_q,attn_gate,ssm_out,... [--target Q4_0] [--dry-run]
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

from gguf import GGMLQuantizationType as QT, GGUFReader, GGUFWriter, GGUFValueType
from gguf.quants import dequantize, quantize

try:
    from gguf.constants import GGML_QUANT_SIZES
except ImportError:  # older layouts
    from gguf.quants import GGML_QUANT_SIZES


def stem(name: str) -> str:
    """blk.7.attn_qkv.weight -> attn_qkv, for --only matching."""
    s = re.sub(r"^blk\.\d+\.", "", name)
    return s[:-7] if s.endswith(".weight") else s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="the pack GGUF (source of the tensors we keep)")
    ap.add_argument("--bf16", required=True, help="a directory of BF16 GGUF shards")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma list of tensor kinds to re-quantize from BF16")
    ap.add_argument("--target", default="Q4_0")
    ap.add_argument("--pack-types", default="Q6_K",
                    help="only re-quantize tensors whose type in --src is in this list (default Q6_K)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    only = {s.strip() for s in a.only.split(",") if s.strip()}
    # the pack's ROCmFPX types come back from gguf-py as bare numbers (14 = Q6_K), so accept both spellings
    pack_types = set()
    for tok in (t.strip() for t in a.pack_types.split(",")):
        if not tok:
            continue
        pack_types.add(tok)
        if tok.isdigit():
            pack_types.add(int(tok))
    target = getattr(QT, a.target)
    t0 = time.time()

    # ---- index the BF16 shards by tensor name (headers only) ------------------------------
    where: dict = {}
    shards = sorted(Path(a.bf16).glob("*.gguf"))
    if not shards:
        print(f"no *.gguf under {a.bf16}", file=sys.stderr)
        return 1
    for shard in shards:
        r = GGUFReader(str(shard), "r")
        for t in r.tensors:
            where[t.name] = (shard, t)
    print(f"  BF16 index: {len(where)} tensors over {len(shards)} shards ({time.time() - t0:.0f} s)", file=sys.stderr)

    src = GGUFReader(a.src)
    arch = src.get_field("general.architecture").contents()
    w = GGUFWriter(a.out, arch)
    # ---- metadata, with arrays tagged properly -------------------------------------------
    skipped_kv = 0
    for key, fld in src.fields.items():
        if key.startswith("GGUF."):
            continue
        try:
            if fld.types[0] == GGUFValueType.ARRAY:
                w.add_key_value(key, fld.contents(), GGUFValueType.ARRAY, fld.types[-1])
            else:
                w.add_key_value(key, fld.contents(), fld.types[0])
        except Exception as exc:
            skipped_kv += 1
            print(f"  (kv {key}: {exc})", file=sys.stderr)
    print(f"  metadata: {len(src.fields)} fields, {skipped_kv} skipped", file=sys.stderr)

    moved = copied = 0
    missing = []
    bad = []
    for t in src.tensors:
        shp_probe = [int(x) for x in t.shape]
        # 1-D tensors cannot take the [row bytes] convention (the reader counts the single dim as ELEMENTS),
        # so they keep their stored form; they are a few KB each.
        quantizable = len(shp_probe) >= 2 and shp_probe[0] % GGML_QUANT_SIZES[target][0] == 0
        # an empty --only means "no kind filter"; a non-empty one must match
        name_ok = (stem(t.name) in only) if only else True
        type_ok = bool({t.tensor_type.name, t.tensor_type.value} & pack_types)
        if not (name_ok and type_ok and quantizable):
            if not a.dry_run:
                w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            copied += 1
            continue
        hit = where.get(t.name)
        if hit is None:
            missing.append(t.name)
            if not a.dry_run:
                w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            copied += 1
            continue
        if a.dry_run:
            print(f"    {t.name:36s} {hit[1].tensor_type.name:6s} -> {a.target}  "
                  f"{(hit[1].n_bytes / 2**20):.1f} -> {(t.n_bytes / 2**20):.1f} MiB", file=sys.stderr)
            moved += 1
            continue
        raw = dequantize(hit[1].data, hit[1].tensor_type)          # BF16 -> fp32
        q = quantize(np.asarray(raw, dtype=np.float32).reshape(-1), target)
        # raw_shape's last dimension is the ROW's BYTE count for the destination type (mtp_pack's pattern):
        # elements // block * block_bytes.  Passing the element count makes the writer reject or mis-shape it.
        # gguf-py reconstructs t.shape as reversed(header dims) and add_tensor_info expands the LAST
        # dim from bytes to elements, so the row goes FIRST and its byte count LAST: [ne1, ne0//blk*bytes]
        # gives t.shape == (ne0, ne1) - verified on (2560,64), (2560,10240) and (2560,248320).
        blk_elems, blk_bytes = GGML_QUANT_SIZES[target]
        shp = [int(x) for x in t.shape]
        # innermost dim first in ggml order and it carries the byte count: reversed(shp[1:]) + [row bytes]
        rs = list(reversed(shp[1:])) + [shp[0] // blk_elems * blk_bytes]
        declared = blk_bytes
        for d in rs[:-1]:
            declared *= d
        declared = declared * rs[-1] // blk_bytes if False else int(np.prod(rs[:-1] or [1])) * rs[-1]
        # the declared size must equal the bytes we hand over, or every later tensor's offset shifts
        if declared != int(np.asarray(q).nbytes):
            bad.append((t.name, tuple(shp), rs, declared, int(np.asarray(q).nbytes)))
            if not a.dry_run:
                w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)   # keep the old tensor rather than corrupt the file
            copied += 1
            continue
        w.add_tensor(t.name, q, raw_shape=rs, raw_dtype=target)
        moved += 1

    if bad:
        print(f"  !! {len(bad)} tensors whose declared shape does not match the quantized bytes (kept as-is):", file=sys.stderr)
        for n, shp, rs, dec, got in bad[:6]:
            print(f"     {n} shape={shp} raw_shape={rs} declared={dec} bytes={got}", file=sys.stderr)
    if missing:
        print(f"  !! {len(missing)} tensors not found in BF16, copied as-is: {missing[:4]}", file=sys.stderr)
    if a.dry_run:
        print(f"  would re-quantize {moved} tensors from BF16, copy {copied} from the pack")
        return 0

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"  wrote {a.out}: {moved} from BF16 at {a.target}, {copied} copied, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
