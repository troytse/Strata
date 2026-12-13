"""tools/ple_wrap.py - wrap a raw quantized table (no GGUF header) as the engine's one-tensor PLE GGUF.

    python tools/ple_wrap.py --raw <blob> --rows N --dim 160 --type Q8_0 --out <ple.gguf>

The publishers ship the n-gram table inside a whole model file; fetching just that tensor with an HTTP
range request gives a bare blob with no header.  This writes the header the engine's PLE reader expects
(`per_layer_token_embd.weight`, ne = [dim, rows], `strata.ple.format`), and copies the blob unchanged.

Supported here are the fixed-block types the PLE reader knows (bytes per 32 values):
    Q8_0 34, Q5_1 24, Q5_0 22, Q4_0 18, IQ4_NL 18
"""
import argparse
import pathlib
import struct
import sys

ALIGN = 32
CHUNK = 64 << 20
GGUF_TYPE_STRING = 8
GGUF_TYPE_UINT32 = 4

# ggml type id and bytes per 32 values, for the types the PLE reader accepts with a fixed block.
TYPES = {
    "Q8_0": (8, 34),
    "Q5_1": (7, 24),
    "Q5_0": (6, 22),
    "Q4_0": (2, 18),
    "IQ4_NL": (20, 18),
}


def gguf_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_string(key, val):
    return gguf_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + gguf_string(val)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", required=True, help="the bare table blob, rows * row_bytes bytes")
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--dim", type=int, default=160)
    ap.add_argument("--type", required=True, choices=sorted(TYPES))
    ap.add_argument("--src-name", default="", help="what to record as strata.ple.source")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    type_id, block_bytes = TYPES[a.type]
    if a.dim % 32:
        sys.exit("dim %d is not a multiple of 32" % a.dim)
    row_bytes = (a.dim // 32) * block_bytes
    want = a.rows * row_bytes
    raw = pathlib.Path(a.raw)
    have = raw.stat().st_size
    if have != want:
        sys.exit("%s is %d bytes, %d rows x %d needs %d" % (raw, have, a.rows, row_bytes, want))
    print("%s: %d rows x %d B = %.2f GiB, type %s (%d)"
          % (raw.name, a.rows, row_bytes, want / 2**30, a.type, type_id), flush=True)

    kvs = [kv_string("general.architecture", "strata-ple"),
           kv_string("general.name", "PLE n-gram table, %s" % a.type)]
    if a.src_name:
        kvs.append(kv_string("strata.ple.source", a.src_name))
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs)
    head += gguf_string("per_layer_token_embd.weight") + struct.pack("<I", 2)
    head += struct.pack("<QQ", a.dim, a.rows)
    head += struct.pack("<I", type_id) + struct.pack("<Q", 0)
    head += b"\0" * ((-len(head)) % ALIGN)

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with open(raw, "rb") as f, open(tmp, "wb") as w:
        w.write(head)
        left = want
        while left:
            b = f.read(min(CHUNK, left))
            if not b:
                sys.exit("short read in %s" % raw)
            w.write(b)
            left -= len(b)
    tmp.replace(out)
    print("wrote %s (%.2f GiB)" % (out, out.stat().st_size / 2**30), flush=True)


if __name__ == "__main__":
    main()
