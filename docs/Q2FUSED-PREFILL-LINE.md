# The Q2_FUSED line: what it reaches, and why

A one-page handover.  Every number is on one fixed instrument (19K prompt, 400 tokens) and is in
`ROCMFP4-STRATA-FINDINGS.md` sections 8i12-8i61; this file is the result and the configuration.

## The result

| | start | **final** |
| --- | --- | --- |
| prefill | 947 | **1,139.17** (median of five) |
| decode (temp 0.7) | 52.6 | **75.23** (median of five) |
| pack | 3.23 bpw | **2.95 bpw** |

**decode meets the 60-80 criterion with 23% of headroom; prefill is 5.1% short of 1,200**, a target that is 6% above
the highest figure this document records on any pack (8i38).

Against the other packs at their own best settings (8i44): production ROCmFP4 1,050-1,083 / 43.4, UD-Q2_K_XL 1,097 /
51.0 - **this pack wins both axes at 2.95 bpw.**

## The configuration

```
pack   /models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-Q2_FUSED.gguf   (IQ2_XS gate/up + Q2_0 down, 2.95 bpw)
       pack dir .../pack/q2fused;  PLE: qwen38-ple.gguf (Q3_0_ROCMFPX, shared)
flags  --no-prefill-borrow --spec 4 --mtp-max-t 2 --spec-min-p 0.10
       --kv int8 --max-context 32768 --prefill 32768
       --expert-cache 24576 --expert-cache-per-layer --adapt-min-gain 25
       --temperature 0.7 --top-p 0.9          (the decode criterion is a sampling-regime number)
env    STRATA_HC_Q8=1                        (+3.9% prefill, +7.2% decode)
       STRATA_PF_FUSED=1 STRATA_PF_FUSED_KQ=1 STRATA_PF_FUSED_FPX=1
       STRATA_PF_GEMM=1 STRATA_HIP_WMMA=1 STRATA_HC_UPMIX=1 STRATA_PF_HCDOWN=1
       STRATA_WMMA_GEMM=1 STRATA_PF_FUSED_TILE=128 STRATA_PF_OCC=2 STRATA_PF_FUSED_NATIVE=1
```

## What each win is worth

| change | effect | section |
| --- | --- | --- |
| experts onto covered types (IQ2_XS/Q2_0) | prefill 947 -> 1,099 (+16%) | 8i19 |
| the draft budget re-tuned for the pack | decode 38.6 -> 52.8 | 8i17/8i20 |
| `--no-prefill-borrow` | **+8.6% prefill, and the 13% variance with it** | 8i47/8i49 |
| `STRATA_HC_Q8=1` | **+3.9% prefill, +7.2% decode** (gate: `gr_parity` 0 failures) | 8i53 |
| the sampling-regime budget (`mt2 / p0.10`) | +7% decode | 8i55/8i57 |

## Long context (8i56)

| context | prefill | vs 19K | decode | vs 19K |
| --- | --- | --- | --- | --- |
| 19K | 1,111.64 | - | 72.81 | - |
| 38K | 1,105.16 | **-0.6%** | 66.98 | -8.0% |
| 57K | 1,084.38 | **-2.5%** | 65.56 | -10.0% |

**Prefill is flat to 3% out to 57K.  Decode loses 8-10% and the cause is the drafter** (tokens a round 3.53 -> 2.84 with
the acceptance rate *rising*); no draft budget recovers it (8i56/8i57 tried five), and `--spec-min-p 0.10` takes the ~1%
that is threshold-driven.

## What is left, and what it needs

* **prefill's last 5.1%.**  The prompt path averages 14.0 TFLOP/s with its expert phase at 18.3 (8i43); every phase is
  at its own arithmetic limit (8i33 expert kernel, 8i40/8i45 combine, 8i50/8i54 the phases), and the packed ceiling is
  ~1,188 (IQ2_XXS, 8i51/8i52 - which costs 4.9% of decode).  A real win needs a different algorithm in a non-expert
  phase, and `rocprofv3` deadlocks on this engine at 19K and 8K (8i36).
* **the PLE's precision.**  It is Q3_0_ROCMFPX, 22.4 GB, 165 ms, bandwidth-bound; **FP8 or Q8_0 would cost only ~1.4%
  prefill and ~0.3% decode** (8i58) - but the n-gram table exists here only in the Q3_0 form, and
  `tools/ple_fp8_pack.py` needs the original safetensors checkpoint.

## Method notes for whoever picks this up

* **A single prefill run is worth ±2-6%.**  Any A/B needs interleaved arms and a median over 5+; this line caught itself
  three times (8i47, 8i48, 8i60) reading drift as an effect.
* **The borrow mechanism is what made the old numbers noisy** (13% spread); with it off the same configuration repeats
  to 1% (8i49).
* **Check the code, not the comments** - 8i23 and 8i39 both trusted a comment over a test and were wrong.
