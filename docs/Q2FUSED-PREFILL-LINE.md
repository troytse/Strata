# The Q2_0_ROCMFPX line: what was tried, what it gave, and what is left

A one-page handover for the work that took `Q2_0_ROCMFPX_AGENT` from prefill 947 / decode 52.6 to
**prefill 1,138.22 (median of five; `--no-prefill-borrow` + `STRATA_HC_Q8=1`) / decode 67.97** on a fixed instrument, and stopped ~9% short of a
1,200 prefill target.
Every number is in `ROCMFP4-STRATA-FINDINGS.md` sections 8i12-8i28; this file is the index.

## The instrument (do not compare across it)

```
19K prompt (pack/prompt-real-19000.txt), 400 greedy tokens
--expert-cache 24576 --expert-cache-per-layer --adapt-min-gain 25
--mtp <mtp-rt> --mtp-hnorm stream --mtp-draft-vocab <draft_vocab.bin> --lookup-chain 3
--spec 4 --mtp-max-t 4 --spec-min-p 0.10 --kv int8 --max-context 32768 --prefill 32768 --no-prefill-borrow
          (env: STRATA_HC_Q8=1 - worth +3.9% prefill and +7.2% decode, gate-clean)
```

Prefill varies ~9% run to run (1,025 to 1,118 across today's runs) while decode is stable to 0.5%, so over a
prefill number the rep count is what matters. The final three-rep check of the kept pack: prefill 1,120.29 / 1,109.51 / 1,106.40 (median 1,109.51), decode 64.02 / 64.02 / 63.67 (median 64.02), 3.65 tokens a round.

## The pack that is kept

| | |
| --- | --- |
| gguf | `/models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-Q2_FUSED.gguf` (60.78 GiB, 2.95 BPW) |
| pack | `/models/Qwen3.8-Flash-Next/pack/q2fused` (1.5 GB) |
| expert types | `ffn_gate_exps`/`ffn_up_exps` = **IQ2_XS**, `ffn_down_exps` = **Q2_0** |
| PLE | shared `qwen38-ple.gguf` (Q3_0_ROCMFPX) - see `README-PLE.md` in the model dir |
| other tensors | the `_AGENT` ftype's routing, with the 12 FORM tensors forced to F16 |

Its expert types are the whole point: the fused prefill kernel covers `IQ2_XXS/XS/S`, `IQ3_XXS/S`,
`IQ4_XS` gate/up and `Q2_0`/`IQ4_NL` down (`moe_fused_iq.cu`'s `gu_covered`/`d_covered`), and the
`Q2_0_ROCMFPX` types it replaces are not in either list.

## What each change is worth (each verified by the engine's own gates)

| change | effect | section |
| --- | --- | --- |
| type-111 decode kernel (2-bit codes to int8, DP4A) | decode 21.15 -> 27.98 | 8i12 |
| type 111 on `small_mmvq` (4 warps x 4 rows) | 27.98 -> 34.94 | 8i14 |
| the family's types as compile-time constants | 34.94 -> 38.6 | 8i16 |
| `--spec-min-p 0.35 -> 0.20` | 38.6 -> 52.76 | 8i17 |
| **experts requantised onto covered types** | **prefill 947 -> 1,099 (+16%), decode -> 56** | 8i19 |
| `--mtp-max-t 4 --spec-min-p 0.10` | decode -> 63.3 | 8i20-8i21 |
| `FUSED_TILE=128`, `PF_OCC=2` | prefill -> ~1,085-1,118 (+1.3% over the default) | 8i22-8i24 |

## What was tested and rejected

- shared-memory lookup for the code expansion (+2%), four rows a launch (nothing), type 104 on
  `small_mmvq` (-33%), `--mtp-q4 all` (-2.6%),
- IQ2_XXS gate/up (-5% decode, prefill a wash), `STRATA_PF_OCC_W`, `PREFILL_ISSUER`,
  `PREFILL_STREAM_AHEAD`, `SELECT_SIMT`, `SEL_OVERLAP`, tile 64, occ 1/3/4/6, `FUSED_F16`,
  `--prefill 8192` (-3%), a bigger expert cache (profile caps it at 24,576 slots),
- **`--kv k8v4`: -16% prefill for +2% decode** (the wrong trade).

## What is left, precisely

**Prefill needs -7.5%, and it is one kernel.** The phase table (`STRATA_PREFILL_TIMING=1`) puts 16,960 ms
of GPU time on a 19K prompt, with the fused expert gate/up at 3,511 ms for ~30 TFLOP = **8.5 TFLOP/s
against the engine's 14.4 TFLOP/s integer-dot rate (59%)**. That is not occupancy (8i26 corrected 8i25:
the IQ types take the four-blocks-a-WGP variant) and not bytes (~24 GB of expert weights, 101 ms). It is
the shape: **~371 rows per expert** at 19K tokens.

Getting past it means a different inner loop for that shape - fewer live fragments, more rows a wave, or
a split-K - and the fused path is worth +47% over MMQ (8i23), so a rewrite that regresses it costs more
than the 7.5% it chases. **That is the trade to make deliberately, not by accident.**

## decode's ceiling

`--mtp-max-t` 4 through 8 with `--spec-min-p` 0.05-0.10 all land at 3.65-3.70 tokens a round, and the
rate follows the cap. **63.3 is this drafter; 70-80 needs a better draft model, which is model-side.**

## The deployment table (8i44): each pack at its own best flags

| pack | bpw | best flags | prefill | decode |
| --- | --- | --- | --- | --- |
| **Q2_FUSED (kept)** | **2.95** | **`mt4 / p0.10`** | **1,105-1,111** | **63.5-63.7** |
| UD-Q2_K_XL | 3.51 | `mt3 / p0.20` | ~1,097 | 49.9-51.0 |
| Q2_AGENT (the `111/104` pack) | 3.23 | `mt3 / p0.20` | 947 | 52.8 |
| ROCmFP4 (production) | 4.165 | `mt3 / p0.20` | 1,050-1,083 | 43.4 |

**Under one flag set (`mt4 / p0.10`) the other three lose 4-28% of their decode**, so the aggressive draft budget
belongs to the requantised pack - the pack and its draft budget have to move together.

## What 1,200 would need

The prompt path averages **14.0 TFLOP/s** while its expert phase alone runs **18.3** (8i43), so the target needs the
whole path at **15.0 TFLOP/s - 7% over now and 4% above the engine's dense benchmark**. Every phase has its fast
path on and its knobs at their optimum (8i19-8i45); the leftovers are algorithmic (a fused-MoE output with a
different reduction, or a parallel-scan GDN), multi-day work with numerics changes, and `rocprofv3` deadlocks on
this engine's prefill at both 19K and 8K so there is no profile to steer it (8i36).
