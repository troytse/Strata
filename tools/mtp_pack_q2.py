"""tools/mtp_pack_q2.py - build a draft runtime pack from a full Qwen4 gguf whose layer N is the draft.

    python tools/mtp_pack_q2.py --gguf mtp-....gguf --layer 48 --out /root/mtp-bf16-rt

Unlike tools/mtp_rt.py this does the quantisation itself: the file we start from holds the experts in some other
format, so the three projections are quantised to Q2_0 here (ggml's reference rule) and the dense tensors to Q8_0.
The blob assembly is the same four-segment layout that packer uses: gate/up interleaved codes, down codes, then
the two scale planes.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402

add_gguf_py()
import gguf  # noqa: E402

H, FF, NE = 2560, 640, 512
BLOB = 3 * (H * FF * 18 // 64)




# Our file names the draft layer the way the full model does; the engine's draft layer has its own vocabulary, and the
# hyper-connection tensors - which the engine does have, under *_hyper_connection.* - differ only by name and, for the
# four linear maps, by which axis is which.
RENAME = {
    "nextn.enorm.weight": "pre_fc_norm_embedding.weight",
    "nextn.hnorm.weight": "pre_fc_norm_hidden.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    # indexer.q_proj and k_proj are ONE 640-row tensor in the engine (512 + 128), assembled below
    "indexer.q_norm.weight": "self_attn.indexer.q_layernorm.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_layernorm.weight",
    "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
    "hc_attn_inject.weight": "attn_hyper_connection.block_inject_weight.weight",
    "hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
    "hc_attn_down.weight": "attn_hyper_connection.input_mix_weight_down.weight",
    "hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
    "hc_ffn_inject.weight": "mlp_hyper_connection.block_inject_weight.weight",
    "hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
    "hc_ffn_down.weight": "mlp_hyper_connection.input_mix_weight_down.weight",
    "hc_ffn_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
    "nextn.hc_head_norm.weight": "hyper_connection_mixer.hc_norm.weight",
    "nextn.hc_head_down.weight": "hyper_connection_mixer.input_mix_weight_down.weight",
    "nextn.hc_head_up.weight": "hyper_connection_mixer.input_mix_weight_up.weight",
}
# the four mixes and the expert gate are stored with the transposed axis order in our file
# No transposes: the source tensors already carry the axis order the engine reads.  I had transposed the four
# hyper-connection maps and the expert gate on the assumption that our file stored them the other way round, and measuring
# it both ways settled that: transposed gives 0.36 acceptance, untransposed gives 1.00.
NEEDS_T: set = set()
DROPPED: tuple = ()


# The engine reads these as bf16 whatever the packer would prefer: they are small and it does not go through the quantised
# path for them, so writing q8_0 or f32 there is a type mismatch rather than a size one.
BF16_KIND = {"mlp.gate.weight", "mlp.shared_expert_gate.weight", "attn_hyper_connection.block_inject_weight.weight",
             "mlp_hyper_connection.block_inject_weight.weight", "hyper_connection_mixer.block_inject_weight.weight",
             "attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.input_mix_weight_up.weight",
             "mlp_hyper_connection.input_mix_weight_down.weight", "mlp_hyper_connection.input_mix_weight_up.weight",
             "hyper_connection_mixer.input_mix_weight_down.weight", "hyper_connection_mixer.input_mix_weight_up.weight"}

def as_f32(t):
    """A gguf tensor as float32, shaped like `ne` reversed (the numpy memory order of a gguf tensor).

    The element count comes from ne rather than from the array: gguf-py hands BF16 back as raw bytes whose last
    dimension is twice the element count, and not every tensor follows that rule the same way - inferring it cost a
    sixteen-byte tensor where forty thousand values were expected.
    """
    ne = [int(x) for x in t.shape]
    shape = tuple(reversed(ne))
    n = int(np.prod(ne))
    raw = np.asarray(t.data)
    if raw.dtype == np.float32:
        return raw.reshape(shape) if raw.size == n else raw.ravel()[:n].reshape(shape)
    bits = np.frombuffer(raw.tobytes(), dtype=np.uint16)[:n].astype(np.uint32) << 16
    return bits.view(np.float32).reshape(shape)

def q2_0_rows(x: np.ndarray) -> np.ndarray:
    """(rows, H) float32 -> (rows, H // 64, 18): ggml's Q2_0 blocks, fp16 scale then 16 bytes of 2-bit codes.

    ggml picks the signed extreme, sets d = max / -2, rounds x/d and bias+2 into [0, 3], and packs four codes a byte
    low bits first.  A wrong convention here shifts every value by a factor of two rather than breaking the shape.
    """
    b = x.astype(np.float32).reshape(-1, 64)
    mx = b.max(axis=1)
    mn = b.min(axis=1)
    maxv = np.where(np.abs(mx) > np.abs(mn), mx, mn)
    d = maxv / -2.0
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0)
    q = np.clip(np.round(b * inv[:, None]) + 2.0, 0, 3).astype(np.uint8)
    packed = (q[:, 0::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)).astype(np.uint8)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(-1, H // 64, 18)


def q2_0_down(x: np.ndarray) -> np.ndarray:
    """(H, FF) float32 -> (H, FF // 64, 18)"""
    b = x.astype(np.float32).reshape(-1, 64)
    mx = b.max(axis=1)
    mn = b.min(axis=1)
    maxv = np.where(np.abs(mx) > np.abs(mn), mx, mn)
    d = maxv / -2.0
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0)
    q = np.clip(np.round(b * inv[:, None]) + 2.0, 0, 3).astype(np.uint8)
    packed = (q[:, 0::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)).astype(np.uint8)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(-1, FF // 64, 18)


def q8_0(x: np.ndarray) -> bytes:
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def blob_of(gu: np.ndarray, dn: np.ndarray) -> bytes:
    gub = gu.reshape(2 * FF, H // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:FF]
    inter[1::2] = gub[FF:]
    dnb = dn.reshape(H, FF // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    assert len(out) == BLOB, (len(out), BLOB)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    r = gguf.GGUFReader(a.gguf)
    pre = f"blk.{a.layer}."
    src = {t.name[len(pre):]: t for t in r.tensors if t.name.startswith(pre)}
    g = as_f32(src["ffn_gate_exps.weight"])    # (NE, FF, H)
    u = as_f32(src["ffn_up_exps.weight"])
    d = as_f32(src["ffn_down_exps.weight"])    # (NE, H, FF)
    print(f"  gate {g.shape} up {u.shape} down {d.shape}")

    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            gu = np.concatenate([g[e], u[e]], axis=0)        # (2*FF, H): gate rows then up rows
            f.write(blob_of(q2_0_rows(gu).reshape(-1, 18), q2_0_down(d[e]).reshape(-1, 18)))

    lines, off = [], 0
    with open(out / "dense.bin", "wb") as f:
        for name, t in sorted(src.items()):
            if "exps" in name:
                continue
            if any(name.startswith(d) for d in DROPPED):
                continue
            if name == "indexer.q_proj.weight":
                q = as_f32(t)
                k = as_f32(src["indexer.k_proj.weight"])
                part = np.ascontiguousarray(np.concatenate([q, k], axis=0))   # 512 + 128 = the engine's 640 rows
                data = q8_0(part)
                f.write(data)
                lines.append(f"self_attn.indexer.index_qk_proj.weight q8_0 {part.shape[0]} {part.shape[1]} {off} {len(data)}")
                off += len(data)
                continue
            if name == "indexer.k_proj.weight":
                continue
            if name == "nextn.eh_proj.weight":
                arr = as_f32(t)                       # (5120, 2560): the two input halves side by side
                for half, out_name in ((0, "fc_embedding.weight"), (1, "fc_hidden.weight")):
                    part = np.ascontiguousarray(arr[:, half * H:(half + 1) * H])
                    data = q8_0(part)
                    f.write(data)
                    lines.append(f"{out_name} q8_0 {part.shape[0]} {part.shape[1]} {off} {len(data)}")
                    off += len(data)
                continue
            out_name = RENAME.get(name, name)
            if name in NEEDS_T and not os.environ.get("MTP_NO_T"):
                arr = np.ascontiguousarray(arr.T)
            arr = as_f32(t)
            if out_name in BF16_KIND:
                # true bf16: the top sixteen bits of the float32, not IEEE f16 - the two have different bit layouts and
                # writing f16 where bf16 is read scrambles every value while keeping the size right
                u32 = arr.astype(np.float32).view(np.uint32)
                data = (u32 >> 16).astype(np.uint16).tobytes()
                kind = "bf16"
                f.write(data)
                dims = arr.shape if arr.ndim == 2 else (arr.size, 1)
                lines.append(f"{out_name} {kind} {dims[0]} {dims[1]} {off} {len(data)}")
                off += len(data)
                continue
            if arr.ndim == 2 and arr.shape[0] % 32 == 0:
                kind, data = "q8_0", q8_0(arr)
            else:
                kind = "f32"
                data = arr.astype(np.float32).tobytes()
            n_want = int(np.prod([int(x) for x in t.shape]))
            n_got = len(data) // (4 if kind == "f32" else 34 * 4 if kind == "q8_0" else 1)
            if kind == "f32" and len(data) != n_want * 4:
                raise SystemExit(f"{name}: wrote {len(data)} bytes, expected {n_want * 4} for {n_want} values")
            f.write(data)
            dims = arr.shape if arr.ndim == 2 else (arr.size, 1)
            lines.append(f"{out_name} {kind} {dims[0]} {dims[1]} {off} {len(data)}")
            off += len(data)
    (out / "dense.txt").write_text("\n".join(lines) + "\n")
    print(f"  wrote {out}: experts {NE} blobs, dense {len(lines)} tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
