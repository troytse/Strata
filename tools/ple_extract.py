"""tools/ple_extract.py - copy ONE tensor out of a GGUF into a one-tensor GGUF, bytes untouched.

    python tools/ple_extract.py --gguf <model.gguf> --out <ple.gguf> [--tensor per_layer_token_embd.weight]

The PLE n-gram table lives inside the model GGUF as `per_layer_token_embd.weight`, in whatever type that
model was quantized with.  The engine reads it through `--ple-gguf`, which wants a GGUF holding just that
tensor, so this lifts it out without decoding or re-rounding anything (the bytes are the source's own).

Sibling tools: `ple_rocmfpx_pack.py` joins the 16 `ple_ngram_embd.<k>.weight` tables of a ROCmFPX-quantized
file; this one handles the single-tensor form, which is how llama-quantize writes it.
"""
import argparse
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402

ALIGN = 32
CHUNK = 64 << 20
GGUF_TYPE_STRING = 8


def gguf_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_string(key, val):
    return gguf_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + gguf_string(val)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True, help="the source GGUF holding the table")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tensor", default="per_layer_token_embd.weight")
    ap.add_argument("--arch", default="strata-ple",
                    help="general.architecture to write; llama-quantize only opens architectures it knows, "
                         "so pass e.g. qwen3moe when the output is meant to be requantized")
    a = ap.parse_args()

    src, out = pathlib.Path(a.gguf), pathlib.Path(a.out)
    g = GGUFFile(src)
    t = next((x for x in g.tensors if x.name == a.tensor), None)
    if t is None:
        sys.exit("%s not found in %s (%d tensors)" % (a.tensor, src, len(g.tensors)))
    n = t.expected_bytes()
    if n is None:
        sys.exit("%s has an unknown type id %d" % (t.name, t.type_id))
    print("%s: %s, shape %s, type %s (%d), %.2f GiB"
          % (src.name, t.name, t.shape, t.type_name, t.type_id, n / 2**30), flush=True)

    kvs = [kv_string("general.architecture", a.arch),
           kv_string("general.name", "PLE n-gram table"),
           kv_string("strata.ple.source", src.name)]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs)
    head += gguf_string(t.name) + struct.pack("<I", len(t.shape))
    head += b"".join(struct.pack("<Q", d) for d in t.shape)
    head += struct.pack("<I", t.type_id) + struct.pack("<Q", 0)
    head += b"\0" * ((-len(head)) % ALIGN)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with open(src, "rb") as f, open(tmp, "wb") as w:
        w.write(head)
        f.seek(g.data_start + t.offset)
        left = n
        while left:
            b = f.read(min(CHUNK, left))
            if not b:
                sys.exit("short read in %s" % src)
            w.write(b)
            left -= len(b)
    tmp.replace(out)
    print("wrote %s (%d bytes, %.2f GiB)" % (out, n, n / 2**30), flush=True)


if __name__ == "__main__":
    main()
