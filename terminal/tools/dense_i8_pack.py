#!/usr/bin/env python3
"""Build a per-row int8 copy of a pack's DENSE tensors (plan A of Strata/docs/HEADROOM-Q4.md 6.11).

The int8 WMMA kernel (probes/i8_gemm_probe.cu k_i8_tiled) is verified element-exact and measures 42.7 TOP/s, 1.92x the F16
path it would replace.  It needs int8 operands with ONE scale a row, while the pack's dense weights are Q4_K with a scale
every 32 values.  Rather than complicate the kernel, this converts the dense block once, offline:

  dense_i8.bin:
    "DI8\\0" | u32 n_tensors | u32 reserved
    per tensor (alphabetical by name):
      u32 name_len | name | u32 N | u32 K | u64 int8_off | u64 scale_off
    padded to 4096, then the int8 data (N x K, row major) and the f32 scales (N a tensor)

Usage:
  STRATA_GGUF_PY=/root/ROCmFPX/gguf-py python3 tools/dense_i8_pack.py \
      --gguf <dense-Q4_K gguf> --out <dense_i8.bin> [--only kind[,kind...]] [--limit-tensors N]
"""
import argparse, os, struct, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--types", default="12", help="tensor type ids to convert (12 = Q4_K)")
    ap.add_argument("--min-bpw-skip", default="", help="substring filter for names to skip")
    ap.add_argument("--limit-tensors", type=int, default=0)
    a = ap.parse_args()

    gpy = os.environ.get("STRATA_GGUF_PY")
    if gpy:
        sys.path.insert(0, gpy)
    import numpy as np
    from gguf import GGUFReader, quants  # noqa: E402

    r = GGUFReader(a.gguf)
    want = {int(t) for t in a.types.split(",") if t.strip()}
    sel = []
    for t in r.tensors:
        if int(t.tensor_type) not in want:
            continue
        if t.name.endswith("token_embd.weight"):
            continue
        # experts are NOT dense: a 3-D tensor (or a name carrying _exps) stays on its own fused path.
        if len(t.shape) > 2 or "_exps" in t.name or "_shexp" in t.name and False:
            continue
        if "_exps" in t.name:
            continue
        sel.append(t)
    sel.sort(key=lambda t: t.name)
    if a.limit_tensors:
        sel = sel[: a.limit_tensors]
    if not sel:
        print("  nothing selected"); return 1

    entries, blobs, scales = [], [], []
    total_in = total_out = 0
    for t in sel:
        ne = [int(x) for x in t.shape]
        K = ne[0] * (ne[2] if len(ne) > 2 else 1)
        N = ne[1]
        w = np.asarray(t.data, dtype=np.uint8).view(np.uint8)          # raw quantised bytes
        f = quants.dequantize(w, t.tensor_type).astype(np.float32)      # -> f32 [N][K]
        f = f.reshape(N, K)
        amax = np.abs(f).max(axis=1, keepdims=True)
        s = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float32)
        q = np.zeros((N, K), dtype=np.int8)
        nz = (s[:, 0] > 0)
        q[nz] = np.clip(np.rint(f[nz] / s[nz]), -127, 127).astype(np.int8)
        entries.append((t.name, N, K, q, s))
        total_in += w.nbytes
        total_out += q.nbytes + s.nbytes
        print(f"  {t.name:44s} N {N:6d} K {K:5d}  {w.nbytes/1e6:8.2f} -> {q.nbytes/1e6:7.2f} MB", flush=True)

    n = len(entries)
    hdr = 12
    dirsz = sum(4 + len(e[0]) + 4 + 4 + 8 + 8 for e in entries)
    data_off = (hdr + dirsz + 4095) // 4096 * 4096
    off = data_off
    rows = []
    for name, N, K, q, s in entries:
        rows.append((name, N, K, off, q.nbytes))
        off += q.nbytes
    scl_off = (off + 4095) // 4096 * 4096
    off2 = scl_off
    rows2 = []
    for (name, N, K, doff, dsz), (_, _, _, _, s) in zip(rows, entries):
        rows2.append((name, N, K, doff, off2))
        off2 += s.nbytes
    with open(a.out, "wb") as fh:
        fh.write(b"DI8\x00")
        fh.write(struct.pack("<II", n, 0))
        for name, N, K, doff, soff in rows2:
            nb = name.encode()
            fh.write(struct.pack("<I", len(nb))); fh.write(nb)
            fh.write(struct.pack("<IIQQ", N, K, doff, soff))
        fh.seek(data_off)
        for name, N, K, q, s in entries:
            fh.write(q.tobytes())
        fh.seek(scl_off)
        for name, N, K, q, s in entries:
            fh.write(s.astype(np.float32).tobytes())
        fh.truncate(off2)
    sz = os.path.getsize(a.out)
    print(f"\n  {n} tensors -> {a.out}  {sz/1e9:.2f} GB  (in {total_in/1e9:.2f} GB, out {total_out/1e9:.2f} GB)")
    print(f"  data at {data_off}, scales at {scl_off}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
