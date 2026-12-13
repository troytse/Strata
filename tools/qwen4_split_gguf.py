"""qwen4_split_gguf.py - rewrite a llama.cpp-fused qwen4exp GGUF into the split tensor names Strata serves.

Published Qwen4 GGUFs keep three groups of weights fused into one tensor per layer (llama.cpp's converter):

    blk.N.attn_qkv_gate.weight      = attn_qkv (C rows) + attn_gate (V rows)
    blk.N.ssm_beta_alpha.weight     = ssm_beta (HV rows) + ssm_alpha (HV rows)
    blk.N.hc_{attn,ffn}_down_inject = hc_*_down (hc_lr rows) + hc_*_inject (hc rows)

Strata's engine serves the split names (`layout.cpp`), and its dense projections must be QUANTIZED
(`layer.cpp: sform_of()` refuses a float weight), so the attention parts are re-encoded as Q8_0 here and the
SSM/HC parts stay BF16 (the engine reads those as BF16).

Rows are contiguous in the GGUF layout (ne0 is the fast axis), so a split is a row range of the source bytes:
no dequantize/requantize for BF16 parts, and a single BF16->Q8_0 pass for the attention parts.

    python tools/qwen4_split_gguf.py --src MODEL.gguf --out MODEL-split.gguf [--check]

Streams: the source is mmap'd and the output is written in 64 MiB blocks, so a 36 GB file never enters RAM.
"""
from __future__ import annotations

import argparse
import mmap
import pathlib
import struct
import sys

import numpy as np

try:
    from gguf.quants import quantize, dequantize
    from gguf.constants import GGMLQuantizationType as QT
except Exception:  # pragma: no cover - the caller sets STRATA_GGUF_PY for the container
    QT = None
    quantize = None
    dequantize = None

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
    29: "IQ1_M", 30: "BF16",
}
TYPE_ID = {v: k for k, v in GGML_TYPES.items()}
BLOCK = {"Q8_0": 32, "BF16": 1, "F16": 1, "F32": 1}
ALIGN = 32
COPY_CHUNK = 64 << 20


def parse_header(path: pathlib.Path):
    """(version, n_kv, metadata_bytes, tensors[(name, shape, type_name, offset)], data_start)."""
    with path.open("rb") as fh:
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", fh.read(24))
        if magic != 0x46554747:
            raise SystemExit(f"{path.name}: not a GGUF file")
        if version != 3:
            raise SystemExit(f"{path.name}: GGUF v{version}, this tool handles v3")
        meta_start = fh.tell()
        for _ in range(n_kv):
            _skip_kv(fh)
        meta_end = fh.tell()
        fh.seek(meta_start)
        metadata = fh.read(meta_end - meta_start)
        tensors = []
        for _ in range(n_tensors):
            (nlen,) = struct.unpack("<Q", fh.read(8))
            name = fh.read(nlen).decode("utf-8", "replace")
            (n_dims,) = struct.unpack("<I", fh.read(4))
            dims = list(struct.unpack(f"<{n_dims}Q", fh.read(8 * n_dims)))
            type_id, offset = struct.unpack("<IQ", fh.read(12))
            tensors.append((name, dims, GGML_TYPES.get(type_id), offset))
        end = fh.tell()
    return version, n_kv, metadata, tensors, (end + ALIGN - 1) // ALIGN * ALIGN


def _skip_kv(fh) -> None:
    (klen,) = struct.unpack("<Q", fh.read(8))
    fh.read(klen)
    (t,) = struct.unpack("<I", fh.read(4))
    if t == 8:
        (n,) = struct.unpack("<Q", fh.read(8))
        fh.read(n)
        return
    if t == 9:
        (et,) = struct.unpack("<I", fh.read(4))
        (count,) = struct.unpack("<Q", fh.read(8))
        if et == 8:
            for _ in range(count):
                (n,) = struct.unpack("<Q", fh.read(8))
                fh.read(n)
        else:
            fh.read(_scalar_size(et) * count)
        return
    fh.read(_scalar_size(t))


def _scalar_size(t: int) -> int:
    return {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[t]


def plan(tensors, hc_lr: int, hc: int, value_dim: int, qkv_width: int, qkv_type: str = "Q8_0",
         ple_type: str | None = None, embd_type: str | None = None):
    """The output tensor list: (name, shape, type_name, source_index, row_from, row_to)."""
    out = []
    for i, (name, shape, tname, _off) in enumerate(tensors):
        base = name.rsplit(".", 2)
        leaf = ".".join(base[-2:])
        ne0 = shape[0]
        nrows_total = 1
        for d in shape[1:]:
            nrows_total *= int(d)
        ne1 = nrows_total
        if leaf == "attn_qkv_gate.weight":
            assert ne1 == qkv_width + value_dim, (name, ne1, qkv_width, value_dim)
            # A source that is ALREADY quantized (Q6_K/Q4_K, the normal case) is split BYTE-EXACTLY: re-encoding it
            # to Q8_0 and back is a needless ~1% error, and 40 layers compound it.  Only a float source has to be
            # quantized, because the engine's dense GEMV reads a canonical plane pair.
            qt = qkv_type
            if qt == "auto":
                qt = tname if tname not in ("BF16", "F16", "F32") else "Q8_0"
            out.append((name.replace("attn_qkv_gate", "attn_qkv"), [ne0, qkv_width], qt, i, 0, qkv_width))
            out.append((name.replace("attn_qkv_gate", "attn_gate"), [ne0, value_dim], qt, i, qkv_width, qkv_width + value_dim))
        elif leaf == "ssm_beta_alpha.weight":
            hv = ne1 // 2
            out.append((name.replace("ssm_beta_alpha", "ssm_beta"), [ne0, hv], "BF16", i, 0, hv))
            out.append((name.replace("ssm_beta_alpha", "ssm_alpha"), [ne0, hv], "BF16", i, hv, 2 * hv))
        elif leaf in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
            assert ne1 == hc_lr + hc, (name, ne1, hc_lr, hc)
            stem = name.replace("_down_inject", "_down")
            out.append((stem, [ne0, hc_lr], "BF16", i, 0, hc_lr))
            out.append((name.replace("_down_inject", "_inject"), [ne0, hc], "BF16", i, hc_lr, hc_lr + hc))
        elif leaf == "token_embd.weight" and embd_type and embd_type != tname:
            out.append((name, list(shape), embd_type, i, 0, nrows_total))
        elif leaf == "per_layer_token_embd.weight" and ple_type and ple_type != tname:
            out.append((name, list(shape), ple_type, i, 0, nrows_total))
        else:
            out.append((name, list(shape), tname, i, 0, nrows_total))
    return out


def row_bytes(type_name: str, ne0: int) -> int:
    if type_name == "BF16":
        return ne0 * 2
    if type_name in ("F16",):
        return ne0 * 2
    if type_name == "F32":
        return ne0 * 4
    if type_name == "Q8_0":
        return (ne0 // 32) * 34
    if type_name == "Q4_K":
        return (ne0 // 256) * 144
    if type_name == "Q6_K":
        return (ne0 // 256) * 210
    if type_name == "Q5_0":
        return (ne0 // 32) * 22
    if type_name == "Q4_0":
        return (ne0 // 32) * 18
    raise SystemExit(f"row_bytes: no size for {type_name} (ne0 {ne0})")


def bf16_to_f32(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32)


def convert(src_bytes: bytes, src_type: str, ne0: int, rows: int, dst_type: str) -> bytes:
    if src_type == dst_type:
        return bytes(src_bytes)
    if dst_type in ("Q8_0", "Q4_K", "Q5_0"):
        # any source type (BF16, Q6_K, Q4_K, ...): decode to f32, then one pass of the target type.
        if src_type == "BF16":
            x = bf16_to_f32(src_bytes)
        else:
            x = dequantize(np.frombuffer(src_bytes, dtype=np.uint8), QT[src_type])
        return quantize(x.reshape(rows, ne0).reshape(-1), QT[dst_type]).tobytes()
    if src_type == "BF16" and dst_type == "BF16":
        return bytes(src_bytes)
    raise SystemExit(f"convert: {src_type} -> {dst_type} is not implemented")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hc-lr", type=int, default=256)
    ap.add_argument("--hc", type=int, default=4)
    ap.add_argument("--value-dim", type=int, default=4096)
    ap.add_argument("--qkv-width", type=int, default=8192)
    ap.add_argument("--qkv-type", default="Q8_0", choices=["Q8_0", "Q4_K", "Q5_0", "auto"],
                    help="the attention projections' type (Q4_K is what the published dense-Q4K packs serve)")
    ap.add_argument("--embd-type", default=None, choices=["Q8_0"],
                    help="re-encode token_embd (the 35B ships Q4_K; Strata's Q4_K row dequant is a path the 48-layer model never takes)")
    ap.add_argument("--ple-type", default=None, choices=["Q8_0", "F16", "BF16"],
                    help="re-encode per_layer_token_embd to this type (default: copy the source type)")
    ap.add_argument("--check", action="store_true", help="print the plan and exit")
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    out = pathlib.Path(a.out)
    if quantize is None and not a.check:
        raise SystemExit("gguf-py is not importable: set STRATA_GGUF_PY to llama.cpp's gguf-py directory")

    version, n_kv, metadata, tensors, data_start = parse_header(src)
    items = plan(tensors, a.hc_lr, a.hc, a.value_dim, a.qkv_width, a.qkv_type, a.ple_type, a.embd_type)
    print(f"source {src.name}: {len(tensors)} tensors, data at {data_start}")
    print(f"output: {len(items)} tensors")

    # offsets
    offsets, at = [], 0
    for name, shape, tname, _i, r0, r1 in items:
        offsets.append(at)
        at += row_bytes(tname, shape[0]) * (r1 - r0)
        at = (at + ALIGN - 1) // ALIGN * ALIGN
    print(f"output data: {at / 2**30:.2f} GiB")
    if a.check:
        for (name, shape, tname, _i, r0, r1), off in list(zip(items, offsets))[:6]:
            print(f"  {name} {tname} {shape} rows {r0}..{r1} @ {off}")
        return 0

    with src.open("rb") as fi, out.open("wb") as fo:
        mm = mmap.mmap(fi.fileno(), 0, access=mmap.ACCESS_READ)
        fo.write(struct.pack("<IIQQ", 0x46554747, version, len(items), n_kv))
        fo.write(metadata)
        for (name, shape, tname, _i, _r0, _r1), off in zip(items, offsets):
            nb = name.encode("utf-8")
            fo.write(struct.pack("<Q", len(nb)) + nb)
            fo.write(struct.pack("<I", len(shape)))
            for d in shape:
                fo.write(struct.pack("<Q", d))
            fo.write(struct.pack("<IQ", TYPE_ID[tname], off))
        pos = fo.tell()
        fo.write(b"\0" * ((pos + ALIGN - 1) // ALIGN * ALIGN - pos))

        done = 0
        for (name, shape, tname, si, r0, r1), off in zip(items, offsets):
            sname, sshape, stype, soff = tensors[si]
            ne0 = shape[0]
            srow = row_bytes(stype, sshape[0])
            nrows = r1 - r0
            base = data_start + soff + r0 * srow
            nbytes = srow * nrows
            if nrows >= (1 << 20) and stype != tname:
                # the PLE table: convert in row chunks so a 14 GiB tensor never becomes one array
                step = 1 << 20
                for r in range(r0, r1, step):
                    n = min(step, r1 - r)
                    chunk = mm[data_start + soff + r * srow: data_start + soff + (r + n) * srow]
                    fo.write(convert(chunk, stype, ne0, n, tname))
            elif srow == row_bytes(tname, ne0) and stype == tname:
                # straight copy, in chunks
                left = nbytes
                at = base
                while left:
                    n = min(left, COPY_CHUNK)
                    fo.write(mm[at:at + n])
                    at += n
                    left -= n
            else:
                raw = mm[base:base + nbytes]
                fo.write(convert(raw, stype, ne0, nrows, tname))
            pad = (- (off + row_bytes(tname, ne0) * nrows)) % ALIGN
            if pad:
                fo.write(b"\0" * pad)
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(items)}", flush=True)
        mm.close()
    print(f"wrote {out} ({out.stat().st_size / 2**30:.2f} GiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
