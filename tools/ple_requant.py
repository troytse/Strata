"""tools/ple_requant.py - requantize the PLE table between the fixed-block types the engine reads.

    python tools/ple_requant.py --src <ple.gguf> --dst-type Q4_0_ROCMFP4 --out <ple-q4.gguf>

The table is one of the biggest tensors in the model and llama-quantize refuses a bare PLE GGUF
("unknown model architecture: strata-ple"), so this walks the rows itself: decode a row to 160 floats,
re-encode it in the destination type.  Only the pairs the PLE reader knows are implemented.

Q4_0_ROCMFP4 (ggml type 100): 18-byte blocks, 32 values; the low nibble of block[j] is value j, the high
nibble is value j+16; block[16] and block[17] are the UE4M3 scales of the first and second halves.  The
4-bit codes are the family's signed codebook {0,1,2,3,4,6,8,10} with bit 3 as the sign.
"""
import argparse
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402

CHUNK_ROWS = 1 << 16
GGUF_TYPE_STRING = 8
ALIGN = 32

# ggml type ids and bytes per 32 values
TYPE_IDS = {"Q8_0": 8, "Q4_0_ROCMFP4": 100, "Q4_0_ROCMFP4_FAST": 101}
SRC_BLOCK = {"Q8_0": 34}
DST_BLOCK = {"Q4_0_ROCMFP4": 18, "Q4_0_ROCMFP4_FAST": 17}

MAGS = np.array([0, 1, 2, 3, 4, 6, 8, 10], np.float32)   # code & 7 -> magnitude
MAG_MAX = 10.0


def gguf_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_string(k, v):
    return gguf_string(k) + struct.pack("<I", GGUF_TYPE_STRING) + gguf_string(v)


def ue4m3_encode(v: np.ndarray) -> np.ndarray:
    """Positive scales -> the ROCmFP4 UE4M3 byte (see strata/artifact/dequant.hpp for the decode)."""
    out = np.zeros(v.shape, np.uint8)
    v = np.maximum(v, 0.0)
    live = v > 0
    # subnormal region: m * 2^-10 for v < 2^-7
    sub = live & (v < 2.0 ** -7)
    out[sub] = np.clip(np.rint(v[sub] * 1024.0), 0, 7).astype(np.uint8)
    # normal: 2^(ex-8) * (1 + m/8)
    nrm = live & ~sub
    if nrm.any():
        x = v[nrm]
        ex = np.floor(np.log2(x)).astype(np.int32) + 8      # value = 2^(ex-8) * t, t in [1,2)
        t = x / np.exp2((ex - 8).astype(np.float32))
        m = np.clip(np.rint((t - 1.0) * 8.0), 0, 7).astype(np.int32)
        ex = np.clip(ex, 1, 15)
        out[nrm] = ((ex.astype(np.uint8) << 3) | m.astype(np.uint8))
    return out


def decode_q8_0(rows: np.ndarray) -> np.ndarray:
    n = rows.shape[0]
    out = np.zeros((n, 160), np.float32)
    for b in range(5):
        blk = rows[:, b * 34:(b + 1) * 34]
        d = blk[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n)
        q = blk[:, 2:34].copy().view(np.int8).astype(np.float32)
        out[:, b * 32:(b + 1) * 32] = q * d[:, None]
    return out


def encode_rocmfp4(x: np.ndarray, fast: bool) -> np.ndarray:
    """(n,160) floats -> (n,18) Q4_0_ROCMFP4 or (n,17) Q4_0_ROCMFP4_FAST blocks.

    Byte j holds two codes: the low nibble is a value from the first 16, the high nibble one from the
    second 16 (dequant.hpp's convention).  Q4_0_ROCMFP4 keeps one UE4M3 scale per 16 values, the FAST
    variant one for the whole 32.
    """
    n = x.shape[0]
    bs = 17 if fast else 18
    out = np.zeros((n, 5 * bs), np.uint8)
    for b in range(5):
        seg = x[:, b * 32:(b + 1) * 32]
        lo, hi = seg[:, :16], seg[:, 16:]
        if fast:
            d = (np.abs(seg).max(1) / MAG_MAX).astype(np.float32)
            d0 = d1 = d
        else:
            d0 = (np.abs(lo).max(1) / MAG_MAX).astype(np.float32)
            d1 = (np.abs(hi).max(1) / MAG_MAX).astype(np.float32)
        blk = out[:, b * bs:(b + 1) * bs]
        blk[:, :16] = encode_half(lo, d0) | (encode_half(hi, d1) << 4)
        blk[:, 16] = ue4m3_encode(d0)
        if not fast:
            blk[:, 17] = ue4m3_encode(d1)
    return out


def encode_half(h: np.ndarray, d: np.ndarray) -> np.ndarray:
    """16 values + their scale -> 16 nibbles (values are code = sign<<3 | magnitude index)."""
    dd = np.where(d > 0, d, 1e-30).astype(np.float32)
    t = h / dd[:, None]
    sign = (t < 0).astype(np.uint8) << 3
    mag = np.abs(t)
    idx = np.abs(mag[..., None] - MAGS[None, None, :]).argmin(2).astype(np.uint8)
    return (sign | idx).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst-type", required=True, choices=sorted(DST_BLOCK))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    g = GGUFFile(src)
    t = next((x for x in g.tensors if x.name == "per_layer_token_embd.weight"), None)
    if t is None:
        sys.exit("no per_layer_token_embd.weight in %s" % src)
    if t.type_name not in SRC_BLOCK:
        sys.exit("source type %s is not one this tool decodes (%s)" % (t.type_name, list(SRC_BLOCK)))
    rows = t.shape[1]
    dim = t.shape[0]
    bs = DST_BLOCK[a.dst_type]
    fast = a.dst_type.endswith("_FAST")
    row_out = (dim // 32) * bs
    print("%s: %s, %d rows x %d -> %d B/row (%.2f GiB)"
          % (src.name, t.type_name, rows, dim, row_out, rows * row_out / 2**30), flush=True)

    kvs = [kv_string("general.architecture", "strata-ple"),
           kv_string("general.name", "PLE n-gram table, %s" % a.dst_type),
           kv_string("strata.ple.source", src.name)]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs)
    head += gguf_string("per_layer_token_embd.weight") + struct.pack("<I", 2)
    head += struct.pack("<QQ", dim, rows)
    head += struct.pack("<I", TYPE_IDS[a.dst_type]) + struct.pack("<Q", 0)
    head += b"\0" * ((-len(head)) % ALIGN)

    out = pathlib.Path(a.out)
    tmp = out.with_suffix(out.suffix + ".part")
    done = 0
    with open(src, "rb") as f, open(tmp, "wb") as w:
        w.write(head)
        for r0 in range(0, rows, CHUNK_ROWS):
            n = min(CHUNK_ROWS, rows - r0)
            f.seek(g.data_start + t.offset + r0 * SRC_BLOCK["Q8_0"] * (dim // 32))
            buf = np.frombuffer(f.read(n * SRC_BLOCK["Q8_0"] * (dim // 32)), np.uint8)
            x = decode_q8_0(buf.reshape(n, 170))
            w.write(encode_rocmfp4(x, fast).tobytes())
            done += n
            if (r0 // CHUNK_ROWS) % 8 == 0:
                print("  %d / %d rows (%.1f%%)" % (done, rows, 100.0 * done / rows), flush=True)
    tmp.replace(out)
    print("wrote %s (%.2f GiB)" % (out, out.stat().st_size / 2**30), flush=True)


if __name__ == "__main__":
    main()
