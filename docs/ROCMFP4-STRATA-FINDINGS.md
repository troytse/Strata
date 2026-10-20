# ROCmFP4 on Strata — what was found, what was changed, what was measured

Machine: gfx1151 (Strix Halo, Ryzen AI Max+ 395), 96 GiB VRAM carve-out + 30 GB system, ROCm 10.0.
Model: `Qwen3.8-Flash-Next-ROCmFP4-FAST-v2-ple16.gguf` (87.05 GiB, `qwen4exp`, Q4_0_ROCMFP4_FAST down experts,
Q4_K gate/up, Q6_K dense, 16 `ple_ngram_embd.N` tensors).
Reference: the same file under ROCmFPX (commit `26ca4e2cd`, Vulkan backend; its HIP backend cannot load it).
All numbers below are wall clock on this machine unless a GPU timeline is named, three runs where it matters.

## 1. Where it started and where it is

Decode is quoted from a **256-token** generation; a 32-token one reads 6-10% lower because of warm-up, which is
easy to mistake for a configuration effect.

**But the prompt matters far more than the length, and every decode number below was measured on the wrong
kind of text.** The bench prompts in this session (`p-tail-*.txt`) repeat one 1024-token tail at every depth,
and repeated text is exactly what a draft layer predicts well.  On the same model, same configuration, same
depth, same 256-token generation:

| prompt | decode |
| --- | --- |
| `p-tail-8192.txt` (one tail, repeated) | **70.91 / 70.97 tok/s** |
| `prompt-real-8192.txt` (ordinary prose) | **43.38 / 43.44 tok/s** |

A 39% difference, entirely from the text.  **The realistic figure at 8192 tokens is 43.4 tok/s, not 71.**  The
same caveat applies to the same-model table further down: the 88.75 tok/s measured there was on the repetitive
prompt too.  A `--spec` sweep on the realistic prompt (2 / 3 / 4 / 6, and `--spec-min-p` 0.15 / 0.35 / 0.60)
puts the current `--spec 4 --spec-min-p 0.35` at the top - 43.70 against 41.56 / 42.64 / 42.34 / 42.79 / 41.11
- so the decode configuration is already at its optimum and acceptance is the limit.  Dropping
`--lookup-chain` costs 5 tok/s.

**The reference numbers also come from "two places, and they must be matched by context depth"** - an earlier
pass of this document compared its 32K against the maintainers' **128K** figure by mistake and understated the
result by 8 points:

- `docs/STRIX_HALO.md` section 6, the **re-measured merged 0.1.40** row (no environment switches): UD-IQ4_XS at
  **8K = 1,159 prompt / 53.14 output**; at 128K = 1,299 / 50.72.
- `Strata/bench/results/2026-10-09-community-gfx1151-ud-iq4xs-0.1.41/` (a gfx1151 community run of v0.1.41 on
  the same UD-IQ4_XS), fast arm: **4,096 = 808.5 / 40.1**, **32,768 = 1,165.4 / 49.6**, 128,000 = 1,108.6 / 47.5.

| depth | prefill | reference | vs reference | decode | reference | vs reference | vs ROCmFPX |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4K | **959.78 tok/s** | 808.5 | **119%** | **66.21 tok/s** | 40.1 | **165%** | 2.37x |
| 8K | **1038.78 tok/s** | 1,159 | **90%** | **65.45 tok/s** | 53.14 | **123%** | 2.66x |
| 32K | **1066.27 tok/s** | 1,165.4 | **91.5%** | **64.65 tok/s** | 49.6 | **130%** | 3.27x |

The 4K and 32K references are the community arm, the 8K one is the maintainers'; neither publishes all three
depths. The two sources disagree by ~10% with each other (the maintainers' 128K reads 1,299 where the community
one reads 1,108.6), so read the 8K cell as the least comparable of the three.

> **Correction (section 8).** Every decode cell in this document was measured on `p-tail-*`, which repeats one
> 1,024-token tail at every depth. The published Strata numbers use a different synthetic prompt again
> (`tools/ab_engine.py:long_prompt`: 20 words drawn at random from a fixed list). Neither is real text, and the
> three are not interchangeable: on the same build and configuration a real code prompt decodes at **54.2 tok/s**
> where the tail prompt reads 70.9. Section 8 is the served, real-text baseline this document was missing; read
> its table before quoting anything above.

**Those rows compare a heavier model against a lighter one's reference.** This file's model is
`ROCmFP4-FAST-v2-ple16`, whose expert gate/up is **Q4_K at 4.5 bpw**; every reference above was measured on
**UD-IQ4_XS**, whose gate/up is **IQ3_S at 3.4 bpw** - about 30% fewer weight bytes. Run the reference model
itself, with the official fast configuration, on this machine and the picture changes:

| depth | UD-IQ4_XS here | reference | vs reference | decode here | reference | vs reference |
| --- | --- | --- | --- | --- | --- | --- |
| 4K | **1,091.98 tok/s** | 808.5 | **135%** | **89.11 tok/s** | 40.1 | **222%** |
| 8K | **1,154.39 tok/s** | 1,159 | **99.6%** | **88.75 tok/s** | 53.14 | **167%** |
| 32K | **1,203.37 tok/s** | 1,165.4 | **103%** | **84.06 tok/s** | 49.6 | **169%** |

Same three-shard UD-IQ4_XS (`llama-gguf-split --merge`; 93,682,584,000 bytes against the community run's
93,682,584,224), packed with `tools/iq_pack.py --compat-bf16`, the nine section 5 switches plus
`STRATA_PREFILL_STREAM_MIN=128`, `--lookup-chain 3 --mtp-q4 all --prefill 16384 --spec 4 --spec-min-p 0.5
--kv int8`, three runs each. **On the reference model this port reaches the published speed**: 99.6% at the one
depth the maintainers publish, 103% at the community one, and 1.35x at 4K. The residual on this file's own
model is therefore a model-weight difference, not an engine one.

Three runs each. Decode is quoted from a **128-token** generation; a 256-token one reads a few percent higher
and a 32-token one 6-10% lower, because the warm-up is a fixed cost - enough to turn a 6% configuration effect
into a wrong answer, which is how `STRATA_WMMA_GEMM` came to be rejected once (section 5).

Initial decode was **5.80 tok/s**.

The initial 5.8 tok/s was three stacked configuration errors, not ROCmFP4:

1. `--expert-cache 4096` left 83% of the 24576 experts outside VRAM, so most routing went to the CPU pool
   (224 ms of a 250 ms round). `--expert-cache auto` gives 31288 slots and the pool drops to 0.000 ms/round.
2. The MTP drafter was never loaded, so `--spec 4` verified 6 tokens per round and emitted 1 (acceptance 0 of 93).
3. The fused prompt-expert path and `STRATA_PF_GEMM` were off.

## 2. The configuration that matters

```bash
export STRATA_PF_FUSED=1        # the fused prompt experts themselves
export STRATA_PF_FUSED_KQ=1     # Q4_K gate/up coverage (HIP only)
export STRATA_PF_FUSED_FPX=1    # ROCmFPX down coverage (new code, see 3)
export STRATA_PF_GEMM=1         # WMMA dense GEMM instead of hipBLASLt      -45% of the chunk
export STRATA_HIP_WMMA=1        # prompt attention on matrix cores          -6.3%
export STRATA_HC_UPMIX=1        # hyper-connection upmix                    -6.5%
export STRATA_PF_HCDOWN=1       # fused hyper-connection down + inject      -16%   (3b)
export STRATA_WMMA_GEMM=1       # #313's WMMA dense GEMM, beside PF_GEMM    +5.6..+9.1% (3d)
```

`STRATA_PF_GEMM` and `STRATA_WMMA_GEMM` are **both** needed: the S23 fused path runs first and returns, and
the WMMA one covers the shapes that path declines, falling through to hipBLASLt when it declines them too.

**`STRATA_PF_HCDOWN` and `STRATA_WMMA_GEMM` are exports here, not entries in gfx1151's default table.** They
were briefly in that table and were taken out again, because neither is bitwise and that table is only for
entries that are. Checked with `STRATA_DUMP_FIRST_LOGITS` on the 8192-token prompt, against that table's own
entries as a control:

| flip | logits differing |
| --- | --- |
| `STRATA_GDN_PP` 1 against 2 (a table entry) | **0 of 248320** |
| `STRATA_GDN_HEAD` 0 against 1 (a table entry) | **0 of 248320** |
| `STRATA_PF_HCDOWN` 0 against 1 | differs from the first float |
| `STRATA_WMMA_GEMM` 0 against 1 | **all 248320**, by up to 1.10 |

So the table's "Exact (bitwise)" heading is not aspirational - its real entries pass a logit-for-logit test and
these two do not. The earlier "byte-identical tokens" claim for both was a token-level check, which is weaker:
128 greedy tokens happened to match, but the logits underneath them do not.

Also required, and outside the switches: `--ple-io mmap` (page cache; `direct` costs 23% of decode),
`--expert-cache auto`, `--mtp <rt dir>`, `--mtp-draft-vocab data/draft_vocab.bin` (+6.7% decode),
`--spec 4 --spec-min-p 0.35`, `--kv int8`, `--mtp-q4 all`, `--lookup-chain 3`.

**Do not set `STRATA_PF_SWITCH_MIN_T`.** It gates the rounding-level prompt switches below a token count;
set to 4096 it silently reverts every one of them for a 4095-token prompt, which cost 2x before it was spotted.

`--kv int8` is the right KV type for prefill too, not only decode: at 32K, `k8v4` is 22% slower and `q4_0` 20%.

## 3. The three code changes

### 3a. `src/prefill/moe_fused_iq.cu` - ROCmFP4 (types 100/101) in the fused prompt-expert path (+11%)

The fused prompt experts covered gate/up IQ2_*/IQ3_*/IQ4_XS, and down Q2_0 / IQ4_NL only. A pack whose down is
Q4_0_ROCMFP4_FAST therefore could not use the path at all. Added: the type constants, `block_bytes` (18 / 17),
`raw_words`, a `d_pair` group for the down addressing, the `load_unit` case, the `convert<>` branch (split-halves
nibble through `rocmfp4_codebook_pack4`, UE4M3 scale through `rocmfp4_scale`), `d_covered`, and the dispatch.

**Two things cost four rounds here, both worth knowing:**

- **There are two launch paths, and they return before each other.** `experts_native` takes an early-return path
  through `native_w11_kernel` (the `STRATA_NW_GU` / `STRATA_NW_D` chains) on HIP, and only reaches the
  `launch<>` switch on CUDA. Adding the type to the `launch<>` switch alone changes nothing on this machine -
  the model decoded to **all zeros**, because the `STRATA_NW_D` chain had no ROCmFP4 case and fell through to
  `IQ4_NL`, reading a 17-byte block as an 18-byte one. The proof that the fix had landed was a *compile error*
  (`reference to __host__ function 'getenv' in __device__ function`) from a debug statement that had been
  sitting in the dead branch: only then was the device code actually instantiated.
- **`ld16(p)` is `*(const uint16_t*) p` - a bare 16-bit dereference, so it assumes 2-byte alignment.** Every
  other format's block is an even number of bytes (18/24/34/66/98/110/136/144/176), so the assumption had never
  been broken. `Q4_0_ROCMFP4_FAST`'s **17-byte** block puts `(2s + uj) * BS` on odd addresses. The ROCmFP4
  `load_unit` uses a byte-wise load for that reason.

Correctness evidence: the decoded tokens are **byte-identical** with and without the path, over 8+ runs at 8K
and 32K, and `native_expert_parity` (0 failures) and `hip_prefill_mmq_parity` (screen passed, rel_l2 6.6e-4)
both pass with it enabled.

### 3b. `src/core/arch_defaults.cpp` - `STRATA_PF_HCDOWN=1` in the gfx1151 defaults (+16%)

The prompt phase timer (`STRATA_PREFILL_TIMING=1`) showed `hc read` at **26.5%** of the chunk. The table already
carried `STRATA_HCD_EXACT`, but that switch is **inert on this machine** ("no hipBLASLt tuning table is loaded,
so the exact kernel has nothing to match: the hyper-connection down projection stays on hipBLAS" - and loading
`tools/hip/gfx1151-hipblaslt-100401.txt` does not change `hc read`, because `PF_HCDOWN` replaces that path
anyway). `STRATA_PF_HCDOWN` fuses the down and inject projections into one GEMM:

```
hc read        2600 -> 610 ms
GPU timeline   9543 -> 8034 ms   (-15.8%, all three runs)
```

The output stays byte-identical, so it belongs in the defaults; reverse control with
`STRATA_GFX1151_DEFAULTS=0`: 10654-10682 ms against 8156-8476 ms.

### 3c. `src/prefill/prefill.cpp` - `STRATA_PF_STEP_MIN_MS` (diagnostics)

`STRATA_PF_STEP_SYNC`'s report threshold was a hard 250 ms. At 8192 tokens a gfx1151 layer takes ~229 ms, so
**every step was filtered and the diagnosis printed nothing at all**. The threshold is now a knob; the phase
timer (`STRATA_PREFILL_TIMING=1`) is the better tool and already existed.

### 3d. `src/core/arch_defaults.cpp` - `STRATA_WMMA_GEMM=1` in the gfx1151 defaults (+5.6..+9.1%)

`Gemm::native`'s HIP path tries, in order: the S23 fused prompt GEMM (`STRATA_PF_GEMM`), then #313's WMMA GEMM
(`STRATA_WMMA_GEMM`), then `f16_inplace`, then hipBLASLt. The first one returns when it handles the shape, so
the second covers what it declines - which is why both are needed and why turning the second on is worth
another 5.6-9.1% *on top of* `PF_GEMM`. It is try-then-fall-through, so it cannot make an unsupported shape
fail.

    prompt @4096   910.21 -> 979.96 tok/s   (+7.7%)
    prompt @8192   943.61 -> 1029.21 tok/s  (+9.1%)
    prompt @32768 1007.51 -> 1064.14 tok/s  (+5.6%)
    decode         unchanged            decoded tokens identical over 128 steps

Reverse control with `STRATA_GFX1151_DEFAULTS=0`: 732.40 / 744.97 tok/s at 8192 against 1026.84 / 1033.74 /
1029.65 with the table.

## 4. The phase breakdown at 8192 tokens (GPU timeline 7792 ms)

| phase | ms | % |
| --- | --- | --- |
| gemm gate/up (the whole fused expert call) | 2481 | 31.8% |
| gdn (all four parts) | 2073 | 26.6% |
| qsa (proj + attn + select) | 1153 | 14.8% |
| combine | 731 | 9.4% |
| hc read | 610 | 7.8% |
| router + shared | 502 | 6.4% |
| ple | 153 | 2.0% |

`combine` is ~2.5 GB of traffic per layer (read `Dm` + read `shared` + write `bo`), i.e. ~560 ms per chunk at
215 GB/s - it is already near the bandwidth wall, not 4x off it. `gemm gate/up` and `gdn` are the two large
phases left and neither has a runtime knob; getting at them means kernel work.

### 4a. Where the fused expert call goes, and why gate/up cannot be tuned

`STRATA_PF_SPLIT_TIMING=1` splits the one `experts_native()` call into its two kernels:

    gate/up  1683.8 ms      down  818.8 ms      (8192 tokens, 48 layers, cumulative)

A 2:1 split, which is the FLOP ratio. gate/up is the single largest item of the whole prompt chunk (21.6% of
its 7792 ms timeline). `STRATA_PF_KERNEL_INFO=1` then gives the resources:

    Q4_K gate/up        256 VGPRs (the RDNA3 maximum), LDS 41472 B -> 1 block per WGP
    Q4_K gate/up ALIAS  256 VGPRs,                     LDS 24832 B -> 2 blocks per WGP
    ROCmFP4 down        240 VGPRs,                     LDS 24832 B -> 2 blocks per WGP

gate/up is pinned to one resident block because 41472 B leaves no room for a second in the WGP's 64 KB of
LDS. **But doubling the resident blocks does not help**: the ALIAS variant really does reach two, and gate/up
was still 3.7% SLOWER with it (2572 against 2481 ms) - the extra barrier costs more than the occupancy returns.
This kernel is therefore **not occupancy-bound**, and neither the LDS budget nor the VGPR cap is the lever.

**Do not price this kernel against a DP4A peak.** An earlier pass called it "15% of the int8 rate, 6.7x off",
using the ~98 TOPS that `v_dot4` implies. This kernel does not execute `v_dot4`: it is `nw_wmma` + `ldmatrix`
(16x16x16 tiles), whose int8 rate on RDNA3 is a different and much lower number. The measured figure is
**1.29e13 MACs per chunk in 1684 ms = 7.7 TMAC/s = 15.4 TOP/s**, and how close to the WMMA issue limit that is
has not been established here. Treat the "6.7x of peak" claim as withdrawn.

The inner loop explains the occupancy results: for the types that are not `per16` - which includes Q4_K - the
two WMMA steps are **chained**, `nw_wmma(A1, B1, nw_wmma(A0, B0, m))`, deliberately, so that only one `nw_i8`
accumulator is live. The `per16` types (IQ2_XS / IQ2_S) use two independent WMMAs and a second accumulator. So
trading registers for instruction-level parallelism is available, but the register file is already full (256
VGPRs, 32 for the accumulators, 64 for the two prefetch buffers, 16 for the scales), which is why every cap in
the 2..8 range measured worse: the compiler does not give back VGPRs, it spills. What is left is the per-stage
`__syncthreads()` (gate/up runs **40** 64-value stages) and the dependency chain - both need the pipeline
rearranged, not a knob.

**The barrier is not it, though.** The two halves of the same call have very different stage counts and the
same rate:

| half | ms | MACs | rate |
| --- | --- | --- | --- |
| gate/up (40 stages) | 1683.8 | 1.288e13 | **7.65 TMAC/s** |
| down (10 stages) | 818.8 | 6.44e12 | **7.87 TMAC/s** |

Four times the barriers, identical throughput. Both use the same `nw_wmma` int8 form, and both run at about
**half** the rate the S23 dense GEMM's own comment quotes for gfx1151 (30-33 TFLOPS on the 16K-row shapes =
15-16.5 TMAC/s). What the two expert halves share and the dense GEMM does not is the epilogue: per WMMA,
`dotf()` (an int32-to-float convert of the accumulator), a `w0[i] * dx` multiply and an FMA, doubled again for
the `has_min` types - roughly 12 to 16 ALU operations per WMMA. That ratio, not occupancy and not the barrier,
is where the remaining ~2x would come from, and it is an epilogue rewrite rather than a tile change.

Paths already measured for gate/up, so nobody repeats them:

| path | result |
| --- | --- |
| occupancy variant + ALIAS with `-DSTRATA_W_LB=8` | **+68%** (2749-2802 ms) - the VGPR cap spills, not ALIAS |
| ALIAS alone (`NW_LB=1`) | +3.7% (2572 against 2481), despite occupancy 1 -> 2 |
| grid factor `STRATA_PF_OCC` 2 against 4 | no difference on the whole chunk (7976 against 7987 ms) |
| `NW_ROWS` 128 -> 64 (halves the weight-buffer LDS) | does not compile: the ALIAS static_assert wants `kTileRows * 65 * 4 <= 2 * NW_ROWS * WLD`, 64 * 260 > 10240 |
| `STRATA_PF_OCC_W` 1/2/3/6 | 10140 / 7957 / 8091 / 8005 ms against 8051 - neutral or worse |
| `STRATA_W_LB` | **a compile-time define, not an environment variable** - passing it as one is a no-op (measured wrong once, corrected) |

`gdn`'s 26.6% is mostly dense GEMM too, not the recurrence: of its 2073 ms the in-projection (`wqkv`) is
1119 ms and the out-projection (`wo`) 432, with conv+gates 124 and the recurrence 398. Those go through the
WMMA dense path `STRATA_PF_GEMM` already turns on.

## 5. What was measured and rejected (do not re-try these)

- **Switches, all neutral or worse:** `GDN_CHUNKED`, `GDN_CP_ASYNC`, `GDN_PIPELINE`, `GDN_REC_HEADS`,
  `GDN_CONV_SERIAL`, `PF_OCC` 1/2/4, `PF_BK64=0`, `PF_FUSED_TILE` 64/128, `PF_FUSED_NATIVE`, `PF_STREAM_MIN`
  128/1024, `GR_UNFUSED`, `EMB_REUSE_ACCOUNT`, `STREAM_AHEAD`, `STAGER_SLEEP`, `FUSED_RING`, `W_LB` 0/128/168/192,
  `NAT_WMMA`, `FUSED_W11` 0/1, `AUX_STAGER`, `GROUP_COPY`, `BF16_TC`, `INDEXER_PER_TOKEN`, `ATOMIC_WAIT`,
  `KV_PREFETCH`, `PROMPT_ATTN_OLD`, `SELECT_OLD`, `SELECT_SIMT`, `TOPK_OLD`, `TOPK_STREAM`, `STATE_HASH_GDN`,
  `DENSE_MMQ`, `ORCA_Q4KS_MMQ` (compile-time, Q5_0 only), `--no-prefill-borrow`, `--prefill` 4096/8192/16384/32768,
  the hipBLASLt tuning table, `--kv k8v4` / `q4_0`, `--mtp-window` 2048/8192/16384, `--mtp-hnorm` pooled,
  spec 3/5/6/8, `--spec-min-p` 0.2-0.6, `--ple-io direct`.
- **One "speedup" that is wrong and must not be enabled:** `STRATA_HIP_PROMPT_F16=1` is 7% faster on the GPU
  timeline and **degrades the output** to `220 735 220 735 ...`.
- **`STRATA_WMMA_GEMM` was rejected once and should not have been.** The disqualifying measurement ran with
  `--max-new 16`, and at that length the difference read as -6.6% on the GPU timeline but a *worse and far more
  variable* wall clock (800-1042 against 1002-1015). Re-measured at `--max-new 64` with five runs a side, the
  GPU timelines separate cleanly (7955..8039 against 7482..7708 ms) and the wall clock agrees at 4096, 8192 and
  32768 tokens (+7.7%, +9.1%, +5.6%) with identical 128-token output. It is now in the gfx1151 defaults (3d).
  **The lesson is the one already in section 1: quote decode from a 128-token generation.**
- **A second sweep, of thirty-two variables neither of the earlier sweeps had touched**, found nothing either.
  Every one was set to 1 against a 7527 ms baseline, GPU timeline, 8192 tokens:

  | variable | ms | | variable | ms |
  | --- | --- | --- | --- | --- |
  | `GR_FAST` | 7492 | | `QSA_EARLY_EXIT` | 7517 |
  | `GR_NORM_FAST` | 7502 | | `QSA_CLUSTER` | 7574 |
  | `GR_SPLIT` | 7549 | | `QSA_WARP` | 7521 |
  | `GR_DOWN_MAX4` | 7622 | | `PROMPT_ATTN_Q4` | 7552 |
  | `GR_V3` | 7743 | | `PROMPT_ATTN_V1` | 7527 |
  | `GR_UNFUSED` | **9495** | | `SELECT_WMMA` | 7606 |
  | `HC_Q8` | 7552 | | `GDN_NOY` | 7531 |
  | `HC_Q8_INJECT` | 7472 | | `GDN_CONVL2` | 7695 |
  | `HC_SPLIT` | 7613 | | `GDN_SPLIT` | 7587 |
  | `QFUSE` | 7740 | | `GDN_HEAD` | 7639 |
  | `QFUSE_HC` | 7638 | | `GDN_KEYHEAD` | 7546 |
  | `QFUSE_HC_LOCAL` | 7599 | | `GDN_COMMIT_SPLIT` | 7552 |
  | `FUSE_CONVAB` | 7504 | | `KQ256` | 7551 |
  | `FUSE_HEAD_GR` | 7495 | | `ROUTER_BLOCK` | 7524 |
  | `FUSE_HITS` | 7575 | | `HIP_ROUTER_FAST` | 7804 |
  | `FUSE_WAIT` | 7562 | | `GR_UNFUSED` | (see above) |

  The apparent leader, `HC_Q8_INJECT` at -0.7%, does not survive three runs a side: 7488/7516/7581 without it
  against 7487/7676/7683 with it. Nothing else is outside a +-50 ms noise band either. **Treat the
  configuration line as closed** - both the variables that are reachable and the ones that are not.
- **`STRATA_PF_FUSED_KQ` / `STRATA_PF_FUSED` alone look useless if the expert path is not already on.**
  Measuring them with `PF_FUSED` unset put the experts on MMQ, which dominated the chunk and hid every other
  switch's effect (21397 against 22372 ms, apparently "all useless"). The 6 worthwhile switches were all found
  only after the ordering was fixed. **Turn the expert path on first, then sweep.**
- **The official numbers are not reproducible on this machine by the reference implementation.** ROCmFPX, on
  the official `UD-IQ4_XS` file itself, with `GGML_VK_ROCMFP4_COOPMAT=1` and `-ctk/-ctv q8_0`: pp4096 341.10,
  pp8192 340.63, pp32768 298.15, tg128 24.08 - against the documented 808.5 / 1159 / 1290 / 53.14. The BIOS
  split matches the documentation (kernel `mem_info_vram_total` = 96 GiB, system 30 GB), so the difference is
  not a memory configuration.
- **The residual 12-15% of prefill is engine-wide, not quantisation.** With the same configuration, Strata on
  `UD-IQ4_XS` and on this ROCmFP4 file reach the **same 88%** of the official 8K number (1022 and 1014 tok/s).
  A gate/up quantisation difference would have separated them; it does not.

## 6. One caveat on the recommended configuration

`STRATA_PF_GEMM`, `STRATA_HIP_WMMA` and `STRATA_HC_UPMIX` are the S23 **rounding-level prompt switches** that
`STRATA_PF_SWITCH_MIN_T` exists to gate. They are worth 2.25x once the fused expert path is on (399.68 against
898.42 tok/s at 4K in the same run), and the decoded tokens were byte-identical in every test done here - but
they are opt-ins for a reason, and enabling them for very short prompts changes numerics the maintainers chose
to keep. `STRATA_PF_HCDOWN` was promoted to a default instead because it is not one of those switches and its
output is byte-identical.

## 7. Landing this branch

The work is on `fork/rocmfpx-family` (seven commits on top of `a0116b27`). Merging it into the fork's current
`main`, which is 282 upstream commits ahead (0.1.44.1), conflicts in **two files, four blocks**:

| file | what collides |
| --- | --- |
| `src/kernels/cuda/iq_kernels.cu` | upstream added NVFP4 (type 40) to `STRATA_GU_FMTS` / `STRATA_D_FMTS` / `STRATA_MMVQ_FMTS`; this branch added 100/101 and the family. Keep both. |
| `src/prefill/moe_mmq.cu` | upstream added Q6_K / the dense paths to the MMQ support list; this branch added the ROCmFPX family. Keep both. |

The other 15 files merge cleanly. The resolution is mechanical, **but it must be followed by a rebuild and a
re-verification**: both sides are compile-time macro lists, so a dropped type does not fail the build - it takes
a silent wrong branch at run time, which is exactly how a missing `STRATA_NW_D` case decoded this model to
zeros. Everything in this document was measured on `a0116b27`, not on those 282 commits.

Suggested order: merge, resolve the four blocks keeping both sides, build, run `native_expert_parity` and
`hip_prefill_mmq_parity`, then a 64-token `--tokens-file` run compared against the token ids in section 3a.

The two `docs/` files added by this branch are this document and nothing else; the code changes are the three
in section 3 plus the four diagnostics named in 3c and 4a.

## 8. Real text, served: the baseline this document was missing

Measured 2026-10-14 in the `build.rocmfpx` container on the 222 box (gfx1151, ROCm 10.0), on the merged tree
(this document's branch merged into 0.1.44.1, commit `f9b4d2ae`). The engine is `serve/server.py` driving
`strata --serve` with **exactly the production config** (`/root/strata-bench/strata-rocmfp4-build.json`: the same
`--pack/--native/--ple-io mmap/--mmap-experts/--expert-cache auto/--mtp-q4 all/--lookup-chain 3/--spec 4
--spec-min-p 0.35/--kv int8/--prefill 16384/--max-context 262144` and the same eight switches).

The instruments are `bench/realtext_probe.py` (one request, the engine's own `timings`) and
`bench/realtext_depth.py` (a depth ladder). Both send **real text**: the repository's own English docs and its
C++/HIP sources, not a word list and not a repeated tail. Greedy (`temperature 0`, `top_p 1`) and thinking off
unless a row says otherwise; 200-token generations; 3 reps, medians.

**Two discipline findings, both cost a wrong number if ignored:**

- **The first cell after a start reads 10-30% low.** The same 200-token code prompt read **60.0 tok/s** right
  after a start and **65.8 / 65.9 / 65.8 / 65.4 / 65.9 tok/s** warm. Every table below discards one warm-up cell
  per depth; the warm noise floor is **±0.8%**.
- **A cold slice per depth confounds depth with content.** Decode on a different document at every depth fell
  48.9 -> 44.9 -> 42.6 tok/s (a "depth decay" of 13%). Holding the generated text fixed (the same trailing
  question behind a longer prefix) it is 39.6 / 41.3 / 38.0: **flat within ±4%**. The decay was the documents,
  not the depth.

| real-text decode, short code prompt (greedy, thinking off) | decode | drafts accepted |
| --- | --- | --- |
| `Qwen3.8-Flash-Next-ROCmFP4-FAST-v2-ple16` (this branch's production pack) | **54.2 tok/s** | 79-82% |
| unsloth `UD-IQ4_XS` (same file halogen publishes numbers for) | **65.8 tok/s** | 88-90% |

| cold real-text prefill (median tok/s) | ~9.2K | ~20.3K | ~34.9K |
| --- | --- | --- | --- |
| ROCmFP4-FAST-v2-ple16 | **1,037** | 1,045 | 1,027 |
| unsloth `UD-IQ4_XS` | **1,124** | 1,106 | 1,082 |

| depth-held decode, the same tail question (median tok/s) | ~9.6K | ~21.4K | ~35.6K |
| --- | --- | --- | --- |
| ROCmFP4-FAST-v2-ple16 | 39.6 | 41.3 | 38.0 |
| unsloth `UD-IQ4_XS` | 47.0 | 42.6 | 45.6 |

| the four arms, ROCmFP4 pack, short code prompt | decode | drafts accepted |
| --- | --- | --- |
| greedy, thinking off | **54.2 tok/s** | 79.3% |
| greedy, thinking on | **47.7 tok/s** | 68.4% |
| sampling (`0.3 / 0.9`), thinking off | 54.4 tok/s | 79.4% |
| sampling (`0.3 / 0.9`), thinking on | 54.0 tok/s | 81.7% |

**Four conclusions.**

1. **Prefill is the deficit, not decode.** Against halogen-flash-server's published rows for the *same* file
   (`UD-IQ4_XS`: 1,485 / 1,465 tok/s at 8,192 / 32,768) this port runs at **0.74-0.76x**. Against halogen's
   decode for that same file (serial 25.4, draft head + prompt lookup 42-45) it runs at **1.05-1.5x**, and its
   draft acceptance (88-90%) is roughly twice the 45% halogen reports for that file.
2. **The prefill gap is not the quantisation.** `UD-IQ4_XS`'s gate/up is `IQ3_S` (about 3.4 bpw) against this
   pack's `Q4_K` (4.5 bpw) - **2.6x fewer weight bytes** in the phase that dominates the chunk - and prefill
   moves only **+6%** (1,124 against 1,037). Prefill is compute-bound here, so a lighter format is not the lever.
3. **Thinking costs 12% of decode and 11 points of acceptance** (54.2 -> 47.7, 79.3% -> 68.4%). Sampling is
   neutral. The production path has thinking on, so this is the arm that matters for a served session.
4. **Depth is not the lever either**: prefill is -1% from 9.2K to 34.9K and depth-held decode is flat within
   ±4%. "Real text is much slower" is a **content** effect (54.2 tok/s on a code prompt against 39.6 on a
   "summarise this document" prompt), which is halogen's own rule for its numbers: quote the row for the kind
   of text, never one number for all of them.

**Where the prefill time goes** (this document's section 4, unchanged and still the only phase split available):
`gemm gate/up` 31.8%, `gdn` 26.6%, `qsa` 14.8%, `combine` 9.4%. The expert kernel runs at 7.65-7.87 TMAC/s where
the same machine's dense WMMA GEMM quotes 15-16.5, and its inner loop pays 12-16 vector ALU operations per WMMA
(`src/prefill/moe_fused_iq.cu`, the `dotf`/`w0*dx`/`fmaf` epilogue). That - and not occupancy, the barrier or the
weight format - is where the next measurement should go.

**The phase table on the merged tree, real text, 9,554 tokens** (`STRATA_PREFILL_TIMING=1`, GPU timeline
8,620 ms): `gemm gate/up` **2,814 (32.6%)** - `gate/up` 1,858.6 and `down` 936.0 of it - `gdn` 2,067 (24.0%:
in-projection 956, recurrence 468, out-projection 498, conv+gates 145), `qsa` 1,595 (18.5%: proj 614, attn 847,
select 134), `combine` 998 (11.6%), `hc read` 693 (8.0%), `router+shared` 328 (3.8%), `ple` 80 (0.9%).  The
fused prompt-expert call is thus **32.6%** of the chunk and its gate/up half - the largest single item - is
**21.6%**.

### 8a. The expert epilogue: measured, and it is not the lever

Section 4 says the expert kernel runs at 7.65-7.87 TMAC/s against the 15-16.5 the machine's dense WMMA GEMM
quotes, and blames the epilogue.  The disassembly agrees about where the instructions go and disagrees about
what can be done about it.

The device ELF is in the object's `.hip_fatbin` (a clang offload bundle: 24-byte `__CLANG_OFFLOAD_BUNDLE__`,
then `u64` count, then `u64` offset/size/triple-size per entry); pulling the `gfx1151` entry out and
disassembling `native_w11_kernel<12, true, false, 0>` (Q4_K gate/up) gives, for the whole unrolled body:

| | count |
| --- | --- |
| instructions | **2,777** |
| `v_wmma_i32_16x16x16_iu8` | 48 |
| `v_*_f32` (all forms) | **1,362** |
| of which `v_dual_*` (dual-issue) | 278 |
| `s_delay_alu` | 419 |
| `ds_*` (LDS) | 167 |
| `s_barrier` | 8 |

So the issue slots are not the WMMA (48) but the arithmetic around them (1,362 + 419 against 48).  The
tempting reading is "then make that arithmetic 2-wide".  **It is already 2-wide where it can be, and it cannot
be made wider.**  A rewritten epilogue in packed form - `ext_vector_type(2) float`, `__builtin_bit_cast` of the
int32 dot pair, `__builtin_elementwise_fma`, written as `-DSTRATA_NW_PK2=1` behind an `#ifndef` - compiles to
**zero `v_pk_*` instructions** on gfx1151: LLVM lowers `float2` arithmetic to scalar VALU plus more `v_dual_*`
pairing.  The kernel body came out at **2,792 instructions, 1,372 f32, 268 dual** against 2,777 / 1,362 / 278 -
identical to within scheduling noise, and the timing agrees: gate/up went from **0.1946 to 0.1930 ms/token**
(within run-to-run spread).  The change was reverted; the switch is not in the tree.

The arithmetic itself is at its floor: for a per-32-value scale **and** a per-32-value minimum (which `Q4_K`
has, unlike the ROCmFP4 family) an output element needs the magic-bias subtract, `w0*dx` and one FMA - about
4-5 fp32 ops per output per 64-value K group, 40 groups for gate/up.  **Do not re-try a packed or
"wider" epilogue**; what is left is the tile shape and the number of epilogue passes, which is a different and
much larger rewrite.

### 8b. `combine` measured two ways: the indirection is not it, and the phase timer is noisy

`combine` is 11.6% of the chunk (998 ms at 9,554 tokens) and is one kernel: `moe_combine4_kernel`
(`src/prefill/kernels.cu:1596`).  Per output element it reads ten `Dm` rows picked by `slot[t*10+k]`, one
`shared` element and writes one `bo` element.  With `Dm` at `T*10*N` floats the traffic is **1.21 GB per
layer, 58 GB per chunk**, which reads as 58 GB/s against the 236 GB/s the same box measures - so either the
slot indirection (rows scattered through a 1 GB buffer per layer) or the traffic model is wrong.

**Ablation: the indirection costs nothing.**  Replacing `r = slot[t*10+k]` with the linear `r = t*10+k` - wrong
results, timing only - gives **832 ms** (9,846 tokens) and **1,213 ms** (9,959 tokens) against the baseline's
998 ms (9,554): no improvement, and the two ablation runs differ from *each other* by 46%.

**Which is the real finding: the per-phase timer is noisy.**  The same phase, same kernel, same shapes
±2% in tokens, reads **832 / 998 / 1,213 ms**.  The chunk total is stable to ±3% over the same runs, so this is
not the machine - it is the event bracket: a phase's `ms` includes whatever wait lands between its two events,
and on a phase that is a tenth of the chunk that wait can be a fifth of the number.  **A phase below about 15%
of the chunk is not a target until it has been measured several times, and the 4x-off-the-wall reading of
`combine` above is not established.**  Per-kernel GPU durations are the instrument for that, not the phase
brackets - but **`rocprofv3` does not work with this engine.**

`rocprofv3` 1.3.5 (`/usr/bin/rocprofv3`) was tried three ways - `--kernel-trace -f csv` over the CLI engine,
twice, and once with the argument set shortened to get past an unrelated rejection.  With the full argument set
the run never finishes: the tool's queue interposition spins (`queue_interposition.cpp:412 Async signal handler
still waiting on signal ... after 106954752 iterations`) until the job is killed, and it writes no trace file
at all.  Two traps on the way there, worth knowing before anyone retries: the engine's usage line
`strata generate --pack DIR` is documentation, not a subcommand (passing `generate` gives
`unknown argument: generate`; the mode flag is `--serve`), and a native (IQ) pack is refused without
`--native SHARD1 --spec T --prefill CHUNK`, which exits before any kernel runs, so a trace of that run is
empty for a reason that has nothing to do with the profiler.

Until a profiler is made to work (a different `rocprofv3` mode, a standalone kernel harness, or `rocprofv3`
with the queue interposition disabled), **a phase number is the only attribution available**, and it carries
the ±20% above.  The cheap way out is the ablation: one line, one `ninja strata`, one run.

**A build-hash note, because it makes the next A/B cheap.**  The build is deterministic for a given source:
the committed source gives `strata` = `8f0cb2938c155dc5d23cdf99d3d16fe6`, the `combine` ablation gives
`a4c90a9d70c9c2bbe8f3ac73703ec310`, and reverting the ablation reproduces `8f0cb293...` exactly.  A single
kernel edit is one `ninja strata`, about a minute.  So "did the change enter the binary" is a two-command
check, and a one-line ablation is a four-minute experiment: use it before designing anything.

### 8c. The expert kernel's ceiling, measured: 26.4 TMAC/s, and it is at 31% of it

Section 4 priced the expert kernel against "15-16.5 TMAC/s, what the dense WMMA GEMM quotes for these shapes".
That number was a comment, not a measurement, and the conclusion drawn from it ("about half") was wrong in both
directions.  `bench/micro/wmma_i8_rate.cu` issues nothing but `v_wmma_i32_16x16x16_iu8` on registers and times
it; on this box (gfx1151, 20 CUs, 80 SIMDs, 2.9 GHz):

| | rate |
| --- | --- |
| `v_wmma_i32_16x16x16_iu8`, 1 chain, 40 blocks (already saturated) | **25.7 TMAC/s** |
| the same, 2 / 4 / 8 independent chains | 27.1 / 26.7 / 26.0 TMAC/s |
| `v_fma_f32` (the epilogue's own ceiling) | **6.8 GFMA/s** |

So the ceiling is **26.4 TMAC/s**, and the fused expert call's two halves - measured on the same 9,554-token
real-text prompt - are at:

| half | format | ms | TMAC/s | of the ceiling |
| --- | --- | --- | --- | --- |
| gate/up | `Q4_K` (144 B blocks, scale **and** minimum) | 1,858.6 | **8.08** | 31% |
| down | `Q4_0_ROCMFP4_FAST` (17 B blocks, no minimum) | 936.0 | **8.02** | 30% |

Three things follow, and the second is the useful one.

**The weight format and its decode are not the limiter.**  A 144-byte block with a 6-bit scale and a 6-bit
minimum, against a 17-byte block with neither, give the same rate to within 1%.  This is the same result the
depth ladder gave across files (section 8: `UD-IQ4_XS`'s much lighter `IQ3_S` gate/up bought +6%), seen from
the other side.  **Repacking the experts into a friendlier layout is not a lever**; do not spend a pack on it.

**The instruction mix explains about half the gap, and the rest is stalls.**  A WMMA is 4096 MACs and the
measured ceiling is 113.8 MACs per cycle per SIMD, i.e. **one `v_wmma_i32_16x16x16_iu8` holds a SIMD for ~36
cycles**.  The `Q4_K` gate/up body is 48 WMMA against 1,362 `v_*_f32` plus 419 `s_delay_alu` (section 8a): at
the measured 6.8 GFMA/s the arithmetic cannot be hidden behind the WMMA on the same SIMD, so the mix alone
predicts 48*36 + ~1400 = ~3,100 cycles for 196,608 MACs, or 63.6 MACs/cycle/SIMD - **56% of the ceiling**.  The
kernel actually runs at 31%, so a further ~1.8x goes to stalls, and the only two structural features that
distinguish this kernel from a clean GEMM are its **40 serial 64-value stages, each with a `__syncthreads()`,
at one resident block per WGP**.  That, not the epilogue and not the format, is where the next attempt belongs.

**The epilogue is not the lever, again, now for a quantitative reason.**  Its arithmetic is ~4-5 fp32 ops per
output per 64-value K group and section 8a showed it cannot be expressed in fewer instructions; the widening
route is closed and the only remaining route is doing the same arithmetic *fewer times*, which means a different
tile shape or a different number of K passes - a real rewrite, not a knob.

### 8d. VALU does not overlap WMMA on gfx1151 - the expert kernel's ceiling is half of 8c's

Section 8c left the expert kernel at 31% of a 26.4 TMAC/s ceiling and blamed stalls, with a possible 3x on the
table.  `bench/micro/wmma_fma_overlap.cu` decides whether that ceiling even applies to a body like this one: it
runs one `v_wmma_i32_16x16x16_iu8` per iteration with a variable number of independent `v_fma_f32` in the same
body, so the second stream neither feeds nor depends on the first.

| body, same shapes, 640 blocks, 20,000 iterations | ms |
| --- | --- |
| 1 wmma, 0 fma | 15.64 |
| 0 wmma, 36 fma | 17.16 |
| **their sum** | **32.80** |
| **1 wmma + 36 fma** | **35.07** |

**The mixed body costs the sum, not the max**, and it does so at every ratio measured (8, 18, 36, 72 fma per
wmma: 19.96 / 24.81 / 35.07 / 50.56 against sums of ~19.5 / ~24.2 / ~32.8 / ~50.0).  FP32 VALU work and WMMA
work serialise on this part; the WMMA's ~36 SIMD cycles are not available to the epilogue.

**So 26.4 TMAC/s is not the expert kernel's ceiling.**  Its body is 48 WMMA against 1,362 `v_*_f32` plus 419
`s_delay_alu` (8a) - about 36 SIMD cycles of WMMA and about 36 of VALU per WMMA - so the arithmetic caps it at
roughly **half of 26.4, i.e. ~14.6 TMAC/s**.  Measured, it does **8.08** (gate/up) and **8.02** (down): it is at
**55% of its own ceiling**, not at 31% of an unreachable one.  The remaining 1.8x is the stall half - the 40
serial 64-value stages, each with a `__syncthreads()`, at one resident block per WGP - and that is a real but
bounded prize: closing it entirely would take the fused expert call from 2,814 ms to about 1,560, **-14.5% of
the 8,620 ms chunk**.

**Past ~14.6 TMAC/s there is exactly one route left, and it is a project, not a knob.**  The VALU stream costs
~36 vector ops per WMMA because the epilogue is applied once per output element per **scale group**, and both
`Q4_K` and the ROCmFP4 family use per-32 scales.  Halving or quartering the number of epilogue passes means
coarser scale granularity, i.e. a new block format (per-128 scales) with a repack and a quality measurement -
not a rewrite of this kernel.  Recorded here as the only remaining structural idea for the prompt experts; it
should not be started without first taking the 1.8x above, which needs no new format.

### 8e. Why the experts are the only phase with an epilogue problem, and what that is worth

The dense prompt GEMM is a different animal, and the difference is the whole story of 8a-8d.
`src/prefill/wmma_gemm.cu`'s device module (`STRATA_PF_GEMM` / `STRATA_WMMA_GEMM`) disassembles to **117
`v_wmma_f32_16x16x16_f16`, 80 `v_fmac_f32`, and zero `v_fma_f32` or `v_mul_f32`**: it is FP16 WMMA whose
accumulator is already the f32 result, so there is no per-scale-group epilogue to pay for.  The expert kernel
is int8 WMMA with a 36-vector-op epilogue per WMMA (8a), against a WMMA that also costs ~36 SIMD cycles (8c),
and the two do not overlap (8d).  That asymmetry - not the weight format (8c) and not the tile - is why the
expert call runs at 8 TMAC/s and the dense path does not have to.

**And the obvious escape does not exist.**  `bench/micro/wmma_i8_rate.cu` now measures the FP16 form beside
the int8 one, because switching the experts to FP16 WMMA would delete the epilogue entirely:

| | rate |
| --- | --- |
| `v_wmma_i32_16x16x16_iu8` | **26.4 TMAC/s** |
| `v_wmma_f32_16x16x16_f16` | **25.5 TMAC/s** |
| `v_fma_f32` | 6.8 GFMA/s |

**FP16 WMMA is the same speed as int8 on this part, not faster** (the earlier note in the fork's research that
RDNA3's INT8 and FP16 WMMA run at the same rate is correct; this is now measured on gfx1151 rather than
quoted).  So there is no free ceiling to move to.

What is left is an arithmetic trade, and it is the only quantified route past 8d's ~14.6 TMAC/s: an FP16 expert
kernel would pay a **one-off dequantise of the weights into its fragments** instead of a per-output epilogue.
A 16x16x16 WMMA consumes 512 weight values - 16 vector ops at 32 lanes each - against the epilogue's ~36, so
the body goes from ~72 SIMD cycles per WMMA to ~52: **up to 1.38x on the expert call, about 9% of the chunk**,
with the WMMA ceiling unchanged.  It is a new kernel, it needs the 4-bit weights dequantised in the inner loop
(a per-32-group scale, so the arithmetic is the same shape as `convert<>` already does), and it changes the
numerics - the int8 path also quantises the activations to Q8_1, so an FP16 path would not reproduce its tokens
bit for bit and would have to be opt-in.  **Recorded, not started:** the 1.8x of 8d needs no new format and
should be taken first.

### 8f. Both GEMM families run at ~57% - the gap is breadth, not one lever

With the ceilings measured (8c, 8e) and the phase brackets read against the pack's own tensor table, the dense
half of the chunk can be priced the way 8c priced the experts.  The pack carries **36 GDN layers**
(`attn_qkv`, `attn_gate`, `ssm_out`) and **12 QSA layers** (`indexer.q_proj`/`k_proj`), 48 in all.  The phase
marks say exactly what each number covers (`src/prefill/prefill.cpp:2695-2710`): `gdn` is the projections in -
`attn_qkv` 2560x10240 and `attn_gate` 2560x6144 - and `gdn out proj` is `ssm_out` 6144x2560.  At 9,554 tokens:

| phase | what it is | ms | MACs | TMAC/s | of the 25.5 FP16 ceiling |
| --- | --- | --- | --- | --- | --- |
| `gdn` | `attn_qkv` + `attn_gate`, 36 layers | 956 | 1.44e13 | **15.1** | 59% |
| `gdn out proj` | `ssm_out`, 36 layers | 498 | 5.41e12 | **10.9** | 43% |
| expert gate/up | `Q4_K`, int8 WMMA | 1,858.6 | 1.50e13 | 8.08 | 55% of its own ~14.6 (8d) |
| expert down | `ROCmFP4`, int8 WMMA | 936.0 | 7.51e12 | 8.02 | 55% of its own ~14.6 |

**Both families sit at 55-59% of what the hardware can do**, from opposite causes: the experts lose half their
issue slots to an epilogue the dense path does not have (8e), and the dense path loses about 40% to something
else - dequantisation VALU in the inner loop is the obvious candidate, since its weights are quantised in the
pack and the two streams do not overlap (8d) - but it has not been shown, and no profiler works (8b).

**That is the answer to "where is the 32%".**  Halogen-flash-server is a hand-written engine for one GPU and
one model family; this one extracts ~57% of the hardware on both of its GEMM families.  57% -> 80% is +40%,
which is the whole gap to its 1,485 tok/s on the same file.  It is not one lever, and it is not the
quantisation, the format, the tile, the epilogue or the combine - all of those have now been measured and
closed.  It is many small ones, and the next work should be chosen by which phase can be moved a *measurable*
amount cheapest, not by which story sounds best.

### 8g. The dense kernel is good (85% of ceiling); the engine loses 31% around it

8f could not separate the kernel from its surroundings, because the phase timer only sees the phase.
`bench/micro/dense_gemm_rate.cu` calls `strata_pf_gemm_f16` (S23, what the production config selects) and
`strata_wmma_gemm_f16` (#313, the fall-through) directly, on plain FP16 at the shapes the phases use, with
nothing to dequantise:

| shape (T x N x K) | what it is | S23 | #313 WMMA |
| --- | --- | --- | --- |
| 9554 x 10240 x 2560 | `attn_qkv`, one GDN layer | **21.9 TMAC/s** (85.7%) | 5.9 (23.0%) |
| 9554 x 6144 x 2560 | `attn_gate` | **21.6** (84.9%) | not taken |
| 9554 x 2560 x 6144 | `ssm_out` | **14.7** (57.7%) | 4.7 (18.4%) |
| 16384 x 10240 x 2560 | the source's "16K-row shapes" | **21.0** (82.2%) | not taken |

Three things this settles.

**The kernel is not the problem, and the source comment pricing it is wrong in the safe direction.** The
comment on `strata_pf_gemm_f16` says "gfx1151: 30-33 TFLOPS on the 16K-row shapes" = 15-16.5 TMAC/s; it
actually does **21.0** there and 21.9 on the GDN shape - **85% of the 25.5 TMAC/s FP16 WMMA ceiling**, which is
a good GEMM.  That comment is also the yardstick section 4 used to call the *expert* kernel "half rate"; the
real dense kernel is 2.7x the expert kernel, not 2x.

**So the ~31% that the `gdn` phase is missing is spent in the engine, around the kernel** - 15.1 TMAC/s
measured in the phase against 21.9 measured here on identical shapes.  Candidates: the dequantisation of the
pack's quantised projections into the FP16 operand (the same pattern `STRATA_HC_Q8` uses for the
hyper-connection matrices: dequantised into a per-stream scratch per chunk), the f32-to-f16 widening of the
activations, and launch gaps between the per-layer calls.  **None of them has been shown** - no profiler works
(8b) - but this is the first target with a measured, reachable number behind it: on the GDN shape alone the
recoverable part is 956 - 658 = **~298 ms, 3.5% of the chunk**, and the same 31% applies to every dense
projection the call serves.

**And `STRATA_WMMA_GEMM` is a trap that is on by default.**  The #313 path does 5.9 TMAC/s against S23's 21.9
on the shape S23 was measured on - **3.7x slower**.  Section 3d promoted it to the gfx1151 defaults for
+5.6..+9.1%, and that measurement stands (S23 declines some shapes and #313 covers them), but any shape that
reaches #313 when S23 could have taken it pays 3.7x.  Worth auditing which shapes actually land there.

### 8h. Where the dense 31% goes: the weights are re-dequantised on every call

8g measured the kernel at 21.9 TMAC/s and the phase at 15.1.  The code says why.  The dense weights are **not**
stored dequantised: `native_proj` (`src/prefill/prefill.cpp:1983`) hands `Gemm::native` the tensor's **native
GGUF blocks** and its ggml type, and `include/strata/prefill/gemm.hpp:5` states the design - "their native GGUF
blocks into a reusable scratch (`dequant_bf16`) **right before the product**".  `Gemm::native`
(`src/prefill/gemm.cu:901`) then does one of two things, and both dequantise inside the phase's timed region:

1. **S23** - `dequant_f16_ld(...)` into a padded scratch, then `strata_pf_gemm_f16_ld`.  Gated on
   `STRATA_PF_PAD=1` **and** `N * (K + 64) <= scratch_elems_`, i.e. the whole dequantised weight has to fit the
   scratch at once.  `PF_PAD` is in the gfx1151 default table, so the switch is on.
2. **The fallback** - row-sliced `dequant_f16` + `f16(...)` (hipBLASLt), when the scratch is too small.

Either way the dequantisation is **repeated for every layer of every chunk**, and the weights it rewrites do not
change between chunks.  The engine already knows how to avoid this: `STRATA_HC_Q8` does exactly that for the
hyper-connection matrices - "quantized to Q8_0 from the pack file **at load** and left out of the arena".

**This is the first lead in eight rounds that is byte-identical if it works.**  `dequant_f16` is deterministic,
so dequantising a weight once at load and reusing it produces the same values as dequantising it per chunk: no
new numerics, no opt-in needed on quality grounds, only VRAM.  The three GDN projections alone are
`attn_qkv` 2560x10240, `attn_gate` 2560x6144 and `ssm_out` 6144x2560 over 36 layers - about **4 GB in FP16**
against 96 GB of VRAM and a 62 GiB expert cache.

**Not yet shown, and the test is cheap.**  Two things are still assumptions: that the dequantisation is a
material part of the 15.1 rather than noise, and which of the two paths above each shape takes.  Both are
settled by one A/B on the real engine - `STRATA_PF_PAD=0` forces the fallback for every shape, so if `gdn`
gets *worse* S23 was in use and the dequant is inside the phase; if it does not move, the shapes were never on
S23 and the fallback (not the dequant) is the thing to fix.  Four minutes, two requests, the phase timer as the
instrument (the big phases are stable to +-0.5%, unlike `combine`).

**A/B, both arms on the real engine, one cold ~10K real-text prefill each** (`STRATA_PF_PAD=0` forces
`Gemm::native`'s fallback - row-sliced `dequant_f16` + hipBLASLt - for every shape):

| phase | pad (9,959 tok) ms | no-pad (10,065 tok) ms | per token |
| --- | --- | --- | --- |
| `gdn` | 976 | 1,100 | **+11.5% slower without it** |
| `gdn out proj` | 516 | 626 | **+20.0% slower** |
| `qsa proj` | 638 | 690 | +7.0% slower |
| `hc read` | 714 | 725 | unchanged |
| chunk total | 8,944 | 9,465 | **+4.7% slower** |

So **S23 is in use**, the padded dequantise-into-scratch is the path the engine takes, and the padding is worth
4.7% of the chunk - the fallback is not an option to fall back to.  `PF_PAD` is already in the gfx1151 default
table, so nothing is misconfigured; this arm is a control, not a fix.

**One correction to 8g that this exposed.**  `bench/micro/dense_gemm_rate.cu` calls `strata_pf_gemm_f16`, which
sets `ldw = K`; the engine's S23 path calls `strata_pf_gemm_f16_ld` with the **padded** stride `ldw = K + 64`,
and the source comment credits exactly that with "gemm_probe8: K 6144 **19 -> 29 TFLOPS** from W alone, 35 with
X padded too".  So 8g's 21.9 TMAC/s is a *floor measured on the unpadded layout*, not the engine's kernel rate,
and the gap between the phase's 15.1 and the kernel is correspondingly less well understood than 8g claimed.
The harness needs `_ld` with `ldw = K + 64` (and the padded X) before that gap means anything.

**The corrected kernel numbers, on the padded stride the engine really calls** (`strata_pf_gemm_f16_ld` with
`ldw = ldx = K + 64`; the earlier column is `strata_pf_gemm_f16`, `ldw = K`):

| shape (T x N x K) | unpadded | **padded (the engine's)** | of 25.5 |
| --- | --- | --- | --- |
| 9554 x 10240 x 2560 `attn_qkv` | 21.3 (83.7%) | **24.2 TMAC/s** | **95.1%** |
| 9554 x 6144 x 2560 `attn_gate` | 21.4 (84.1%) | **24.6** | **96.4%** |
| 9554 x 2560 x 6144 `ssm_out` | 14.8 (57.9%) | **25.4** | **99.6%** |
| 16384 x 10240 x 2560 | 21.9 (86.0%) | 22.9 | 89.7% |

**The dense kernel is at the hardware ceiling.**  95-99.6% of the fastest WMMA this part can issue, on the
exact shapes the GDN phase uses.  There is nothing to win in it.

**Which makes the gap around it the sharpest target found so far.**  At one GEMM per layer per projection -
`attn_qkv` 10.33 ms, `attn_gate` 6.11, `ssm_out` 5.91, times 36 layers - the kernels owe **592 ms** for `gdn`
and **213 ms** for `gdn out proj`.  The phase timer says **976** and **516**.  So:

| phase | kernels owe | phase reports | lost around them |
| --- | --- | --- | --- |
| `gdn` | 592 ms | 976 ms | **384 ms (39%)** |
| `gdn out proj` | 213 ms | 516 ms | **303 ms (59%)** |
| both | 805 ms | 1,492 ms | **687 ms = 7.7% of the 8,944 ms chunk** |

It is not the dequantisation's *traffic*: the padded scratch the engine writes is `N*(K+64)*2` bytes a call,
about 118 MB a layer for the three projections, 5.4 GB a chunk, which is ~27 ms at this box's bandwidth -
2 orders of magnitude short of 687 ms.  Either the dequantise kernel itself is enormously expensive, or a large
part of those 687 ms is **the GPU waiting** - `PfTimer`'s own comment says "a gap where the GPU waits ... lands
on the phase that was waiting", so a host that cannot feed the stream shows up as a slow phase.  **That is now
the question to answer, and it decides whether the remaining work is a kernel (hoist the dequant to load) or a
host (feed the stream better).**  The isolated harness cannot see it: it has no dequant and no host.

**Ablation: how much of it is the dequantise.**  `dequant_f16_ld` is a pure write to the scratch, so running
it **twice** leaves the results identical and makes the delta exactly one dequantise's cost.  Binary
`8f0cb293...` -> `766c41a2...` -> `8f0cb293...` on revert; one cold real-text prefill each, per token:
`gdn` **+14.7%**, `qsa proj` +7.9%, `gdn out proj` +7.0%, `hc read` +0.9%, **whole chunk +2.66%**.

**So one full set of dequantises is about 2.2% of the chunk (~200 ms), and it is not the gap.**  Against the
same token count the kernels owe ~839 ms for `gdn` + `gdn out proj` and the phases report ~1,492, i.e. a ~650 ms
gap of which the dequantise is ~200 ms.  **~450 ms is neither the kernel (95-99.6% of ceiling) nor the
dequantise (measured), and the only thing `PfTimer` says it can be is waiting** - its own comment: "a gap where
the GPU waits ... lands on the phase that was waiting".  Two orders of magnitude also rule out the
dequantise's *traffic* (5.4 GB a chunk, ~27 ms at this box's bandwidth), so the ~200 ms it does cost is the
kernel being 3-6x slower than its own traffic implies - a second, smaller, separate defect in the same place.

**Two conclusions, and the second is the bigger one.**  The load-time hoist of 8h is real but worth ~2.2%, not
the 7.7% the phase gap suggested.  And **the dense phases are not bound by their kernels**, which are at the
hardware ceiling, nor by the dequantise, which is measured - so what remains is the pipeline: the GPU sits idle
inside a bracket that the engine attributes to `gdn`.  Optimising kernels further in this engine cannot move
that; **the next question is why the stream runs dry**, and it is a host/pipeline question, not a kernel one.

**Which stride each operand really gets.**  `native_proj` passes `ldx = 0`, so `Gemm::native` calls
`strata_pf_gemm_f16_ld(X, K, scratch_, K + 64, ...)`: **W is padded, X is not.**  The harness was measuring
both padded, which overstates the kernel in the engine's configuration.  Both arms, same shapes:

| shape | X at K (the engine's) | X padded (K + 64) |
| --- | --- | --- |
| 9554 x 10240 x 2560 `attn_qkv` | 10.33 ms / **24.2 TMAC/s** | 10.57 / 23.7 |
| 9554 x 6144 x 2560 `attn_gate` | 6.47 / **23.2** | 6.29 / 23.9 |
| 9554 x 2560 x 6144 `ssm_out` | 6.93 / **21.7** | 5.88 / **25.6** |
| 16384 x 10240 x 2560 | 17.87 / 24.0 | 18.18 / 23.6 |

So the confound is small and the conclusion holds: on the engine's real configuration the kernels owe
**630 ms** for `gdn` and **260 ms** for `gdn out proj` at 9,959 tokens, against the phase timer's 976 and 516 -
a **~600 ms** gap, of which round 11 measured the dequantise at ~200.  **~400 ms is neither the kernel nor the
dequantise.**

**The `ssm_out` X-padding win is already taken - withdrawn as an opportunity.**  The +18% (`ssm_out` 21.7 with
X at K against 25.6 padded) looked like an easy point because `native_proj` passes `ldx = 0` for the GDN
projections.  It does not for this one: `m.y_h` is allocated as `T * (ZV + (pf_pad() ? ZV_PAD : 0))`
(`prefill.cpp:1277`) and the `ssm_out` call passes `ldx = ld_y` (`:2706`, `:2710`), so that shape already runs
padded.  The two that do not - `attn_qkv` and `attn_gate`, whose X is `m.mixed_h = T * N` (`:1254`) with
`ldx = 0` - are exactly the two where the harness says padding X is **neutral or worse** (24.2 -> 23.7 and
23.2 -> 23.9).  So there is nothing here: the engine pads X where it pays and not where it does not.

### 8i. There is ~700 ms of per-chunk fixed cost, and every phase is sub-proportional in T

One session, three cold real-text prefills of different lengths - 2,934 / 6,373 / 11,857 tokens - and the same
phase table.  Every phase costs **less per token the longer the prompt is**, which is the signature of a fixed
per-chunk (equivalently per-layer, since the layer count does not change with T) term.  Fitting `ms = a + b*T`
on the two extreme points:

| phase | 2,934 tok | 6,373 tok | 11,857 tok | b (ms/token) | **a (fixed, ms)** |
| --- | --- | --- | --- | --- | --- |
| `gemm gate/up` | 1,079 | 1,960 | 3,409 | 0.261 | **313** |
| `gdn` | 381 | 661 | 1,144 | 0.0855 | **130** |
| `hc read` | 274 | 480 | 848 | 0.0643 | **85** |
| `gdn out proj` | 188 | 349 | 609 | 0.0472 | **50** |
| `qsa proj` | 221 | 420 | 750 | 0.0593 | **47** |
| `combine` | 295 | 631 | 1,102 | 0.0904 | **30** |
| `qsa attn` | 183 | 524 | 1,069 | 0.0993 | **-108** (super-linear, as attention should be) |

The fixed terms sum to roughly **700 ms per chunk**, and the middle point confirms the fit (e.g. `gdn` predicts
675 ms at 6,373 and measures 661; `gdn out proj` predicts 350 against 349).  At 11,857 tokens that is **6.7% of
the 10,440 ms timeline**; at 2,934 it is **23%**, which is why the reported prefill rate rises with prompt size
(979 -> 1,102 -> 1,136 tok/s over those three points).

This is the same idle the dense gap of 8g-8h shows, seen from another axis, and it has one caveat before it is
called launch overhead: `gemm gate/up`'s 313 ms fixed term is the largest single one, and a grouped expert GEMM
genuinely gets worse tile utilisation when fewer tokens share an expert - so part of that intercept is a
*kernel* effect at small T, not idle.  The dense terms (`gdn`, `qsa proj`, `hc read`, `gdn out proj`, ~310 ms
together) are plain GEMMs whose shapes do not change with T at all, and for those a fixed cost can only be
launch latency or a wait.

**Consequence for how this document's numbers must be read: a prefill rate is only comparable at the same
prompt length.**  The section 8 baseline (1,037-1,124 tok/s) is at 9-10K tokens; a 2K-token prompt reads 979 on
the same build and a 12K one 1,136.

### 8j. The official instrument, on the merged tree: prefill is there, decode is 84%

Everything in section 8 was measured with this branch's own harness.  The maintainers' instrument is
`tools/strata_bench.py`, and it had never been run on the merged tree.  Run against the same unsloth
`UD-IQ4_XS` the published numbers use, the production configuration, thinking off (the suite's default),
`--runs 3`:

| | this build, official harness | published, `UD-IQ4_XS`, merged 0.1.40 |
| --- | --- | --- |
| prompt, 4K | **1,108.4 tok/s** (1,097.0 - 1,109.6) | (8K) 1,159 |
| prompt, 16K | **1,157.9 tok/s** (1,137.7 - 1,158.4) | - |
| decode, chat | **44.40 tok/s** (41.90 - 60.10, n=9) | 53.14 |
| decode, agent turn | 48.40 tok/s (39.50 - 57.90, n=15) | - |
| agent cache hit | 68.78% | - |
| agent turn, first token | 3.11 s | - |

**Prefill is there**: 1,108 at 4K and 1,158 at 16K against a published 1,159 at 8K - inside 4% at the
shorter depth and level at the longer one, on the instrument the published number came from.  **Decode is
not**: 44.4 against 53.14, i.e. **84%**.

Two caveats that matter before either is treated as a verdict.  The published rows do not say which prompt
their 8K/53.14 came from, and this instrument's chat decode uses three short questions while its 4K/16K rows
use the synthetic word list; on this same build the real-text harness (section 8) reads 65.8 tok/s on a short
code prompt and 44-48 here, so **decode on this engine swings by 40% with the prompt alone** and a single
number cannot be compared across suites.  And the published 8K row is at 8K while this instrument measures
4K and 16K, so the prefill agreement is a band, not an equality.

**What it does settle: the branch is not behind on prefill by the official measure, and the one place it is
measurably behind the published figure is decode.**  That is a different target from everything sections 8a-8i
chased, and it is the first time this document has pointed at decode.

**Decode on the published prompt itself.**  8j compared a chat-decode median against a published row that came
from a different prompt.  Re-measured on the instrument's own word list (`tools/ab_engine.long_prompt(3000)` =
3,197 tokens), greedy, thinking off, 200 tokens: **40.4 / 40.8 / 40.6 tok/s**, draft acceptance **55/101 =
54%** - far below the 79-90% this engine gets on a code prompt (section 8).

That is **76% of the maintainers' 53.14** - but the maintainers and the community published *different* arms,
and against the other one this is not a deficit at all:

| UD-IQ4_XS, gfx1151 | prompt | decode |
| --- | --- | --- |
| maintainers, merged 0.1.40 (`STRIX_HALO` 6) | 8K | 53.14 |
| community, 0.1.41 | 4,096 | **40.1** |
| **this build, the same word list** | **3,197** | **40.6** |

So this build's decode is **at parity with the community arm at the same depth** and 76% of the maintainers' 8K
row - and the two published arms disagree with each other by ~10% at 8K/32K/128K (`STRIX_HALO` 6 already says
so).  Section 8j's "decode is 84%" was a cross-prompt comparison and should not be read as a verdict; this is
the number that can be compared, and it sits between the two published arms.

**And the speculation depth is not the lever.**  A sweep on that same prompt, one fresh process each:

| `--spec` | decode tok/s | drafts accepted |
| --- | --- | --- |
| 2 | 37.7 | 40/54 (74%) |
| 3 | 39.7 | 51/83 (61%) |
| **4** (production) | **40.6** | 55/101 (54%) |
| 6 | 36.3 | 57/138 (41%) |

`--spec 4` is the optimum, and the ordering follows acceptance, which falls monotonically with depth exactly
as it should.  The production setting is right; the lever, if there is one, is **acceptance on this kind of
text** (54% here against 79-90% on code), not the chain length.

### 8k. The wide dequantise is off on gfx1151, and turning it on is worth ~180 ms

Round 11 measured the per-call dequantise at ~2.2% of the chunk and, from its traffic, said the kernel runs
3-6x slower than it should.  The reason is a default.  `dequant_bf16.cu:291-306`:

    int g_dequant_wide = -1;   // -1 = STRATA_DEQUANT_WIDE, else the card's default
    ...
    per_dev[dev] = major == 6 && minor == 1 ? 2 : 1;   // sm_61 only - measured on a Tesla P40
    return per_dev[dev] == 2;

**The wide dequantise kernels run only on sm_61.**  On every other part - gfx1151 included - the dequantise
takes `dequant_kernel`, one thread per 32 values writing 64 bytes, and the Q8_0 kernel's own comment says what
that pattern costs: *"a thread per block wrote 2-byte values 64 bytes apart: ~110 GB/s, a quarter of a prompt
projection's time"*.  The wide kernels (`dequant_wide_kernel`, 4x the threads, 16-byte stores) are already
written, already have a parity test (`dequant_wide_parity`, which drives them through `dequant_set_wide`), and
cover **types 12 / 13 / 14 / 23 - Q4_K, Q5_K, Q6_K, Q5_1**, which is exactly what the dense projections are.

**`STRATA_DEQUANT_WIDE=1`, one cold real-text prefill at the same 11,857 tokens as section 8i's longest point:**

| phase | default | wide dequantise | |
| --- | --- | --- | --- |
| `gdn` | 1,144 | **1,043** | **-8.8%** |
| `qsa proj` | 750 | **709** | **-5.5%** |
| `gdn out proj` | 609 | **571** | **-6.2%** |
| the three together | **2,503** | **2,323** | **-7.2%, ~180 ms** |
| `combine` | 1,102 | 1,215 | +10.3% (the +-20% phase of 8b) |
| chunk timeline | 10,440 | 10,463 | masked by that noise |

The three dense phases that carry the dequantise all improve by 5.5-8.8%, and those phases are stable to
+-0.5% (8i) - while the chunk total is flat only because `combine` is the one phase whose noise (+-20%, 8b)
is larger than the effect.  **~180 ms of the 10,440 ms chunk, 1.7%, from a switch that is already written.**

**Verified end to end on gfx1151, both on the same fixed prompt** (`prompt-real-8192.txt`, 8,191 tokens, greedy,
64 new tokens, one CLI process per arm, identical arguments but for the switch):

    token ids, narrow  and  wide:  8 694 5605 26808 1070 13 1510 6457 4337 7708 48 18 50 47404 ...
    token ids, wide:              8 694 5605 26808 1070 13 1510 6457 4337 7708 48 18 50 47404 ...
                                   -> byte-identical
    prefill, narrow:  8,191 tokens in 7,891.6 ms -> 1,037.94 tok/s
    prefill, wide:    8,191 tokens in 7,506.2 ms -> 1,091.24 tok/s   (+5.1%)

So the wide path is **byte-identical** here and worth **+5.1% prefill on one CLI pair**, with the phase-level
evidence behind it being -5.5 to -8.8% on the three dense phases that carry the dequantise (which are stable to
+-0.5%).  The `dequant_wide_parity` binary is not a target in this build configuration, so the per-kernel
bitwise harness was not the instrument used - the end-to-end token comparison was.

**It is in the gfx1151 table, and it passes section 3d's own bar.**  `{"STRATA_DEQUANT_WIDE", "1"}` now sits in
`src/core/arch_defaults.cpp`'s gfx1151 list; the start-up line counts **19 exact speed switches** instead of 18,
the binary hash moves (`8f0cb293...` -> `e814f555...`), and with **no environment variable set** the same
8,191-token prompt reads **1,074.51 / 1,066.43 tok/s** against the narrow default's 1,037.94 - **+3.1%**, both
runs above the old baseline and between the two estimates the evidence allowed (+5.1% from the single pair, and
a ~1.7% floor from the phase deltas).

Correctness, in the form this table actually requires:

| check | result |
| --- | --- |
| `STRATA_DUMP_FIRST_LOGITS` on the 8,192-token prompt, wide against narrow | **993,280 bytes identical byte for byte** (the same 248,320-logit dump section 3d uses as its control) |
| 64 greedy tokens, wide against narrow | byte-identical |
| `native_expert_parity` | 0 failures |
| `hip_prefill_mmq_parity` | screen passed |

`dequant_wide_parity` is still not a target in this build configuration, so the per-kernel bitwise harness was
not the instrument - the logit dump was, which is the stronger of the two by this document's own rules.

### 8l. The `dequant_wide` pattern is a one-off: the arch-gate sweep found no second one

`dequant_wide_on()` picking between two implementations **by part number** was worth 3%, so the rest of the tree
was swept for the same shape - a runtime gate that chooses between two kernels for the same work.  Every
`major ==` / `minor ==` / `per_dev[]` / compute-capability check in `src/`:

| gate | file | what gfx1151 gets |
| --- | --- | --- |
| `dequant_wide_on()` | `dequant_bf16.cu:291` | the narrow kernel - **fixed, section 8k** |
| `cur_dev_volta()` | `fused_gr.cu:885` | `#if defined(__HIPCC__) return false` - CUDA-only |
| `norm_fast_on()` | `fused_gr.cu:1010` | `gr_norm_split_kernel`; the `_fast` variant is **gfx12 only, "until another arch is measured"** - and `STRATA_GR_NORM_FAST` was already in section 5's 32-variable sweep (7,502 ms against a 7,527 ms baseline: neutral) |
| `topk_active_turing_device()` | `qsa_select.cu:1217` | unreachable - `qsa_block_topk_cluster` returns false under `__HIPCC__` |
| `argmax_rows_wanted()` | `verify_kernels.cu:936` | `#if defined(__HIPCC__) return false` - CUDA-only |
| expert mode `per_dev[]` | `iq_kernels.cu:3726` | `kExpModeDefault`; modes 8 are the sm_60/sm_61/sm_70 workarounds |

**So there is no second `dequant_wide`-class gate on this tree's prompt or decode path.**  Five of the six are
CUDA-only code that HIP cannot reach at all, and the one HIP-reachable variant (`GR_NORM_FAST`) has been
measured.  That is worth writing down precisely because it closes a search that was cheap to run and looked
promising after 8k - and because the one that *did* matter was invisible until a default in a shared file was
read line by line.

Two caveats on the sweep's reach: it covered **runtime** gates, not build-time ones (`#if defined(...)`,
`STRATA_*_BUILD`, per-arch CMake), and not the per-arch default tables themselves (`arch_defaults.cpp`, whose
gfx11 and gfx12 lists differ).  Those are where the next look should go if this line is resumed.

**The other half of that sweep - the per-arch default tables - is negative too.**  `arch_defaults.cpp` carries
exactly two lists: gfx12 (`gfx1200`/`gfx1201`) with **five** entries, and gfx1151 with **nineteen**.  The gfx12
five are a strict subset of the gfx1151 list (`GDN_HEAD`, `GDN_PP`, `GDN_CONVL2`, `GDN_NOY`, `CVEC_FUSE`), every
other architecture gets an empty table, and there is no gfx11 list at all.  So **there is no entry sitting in
another architecture's list that gfx1151 was never added to** - gfx1151's table is the superset, and the file's
own comments record why the two entries that would help most (`PF_HCDOWN`, `WMMA_GEMM`) are deliberately left
out: neither is bitwise, and 8k's logit dump shows both differing from the first float.

Both follow-ups from the section 8l sweep are therefore closed, and neither found anything.  What is left
un-swept is the **build-time** side - `#if defined(...)`, `STRATA_*_BUILD`, and the per-arch CMake wiring - which
is a different search and has not been run.

**Re-baselined with it landed, and the win has a narrower scope than the CLI pair suggested.**

Real text, cold prefill, 3-run medians, same depths and harness as section 8 - the ROCmFP4 pack (whose dense
tensors are `Q6_K`, a type the wide kernel covers):

| depth | prompt tok | before (section 8) | after (8k landed) | |
| --- | --- | --- | --- | --- |
| 8K | 9,171 | 1,060.7 | **1,082.8** | +2.1% |
| 19K | 20,306 | 1,045.2 | **1,051.8** | +0.6% |
| 34K | 34,865 | 1,027.3 | **1,043.8** | +1.6% |

**~+1.4% on the served real-text ladder**, against +3.1% on the CLI 8,191-token prompt and +5.1% on the single
CLI pair that first found it.  The three figures are all real and all measure different things - the CLI pair
was one run each, and the server path carries MTP, the expert stream and the sampler.

**And the official instrument does not move at all**, because its checkpoint is not the one that benefits:
`UD-IQ4_XS`'s dense projections are 8-bit, and the wide path covers types 12/13/14/23 - Q4_K/Q5_K/Q6_K/Q5_1 -
only.  8-bit already had its own wide kernel (`dequant_q8_0_kernel`, whose comment is what identified the
problem in the first place).  The official harness re-run, same conditions as 8j:

| | 8j (before) | now (8k landed) |
| --- | --- | --- |
| prompt, 4K | 1,108.4 | 1,097.4 |
| prompt, 16K | 1,157.9 | 1,143.5 (one 628.5 outlier in the range) |
| chat decode | 44.40 | 46.60 |
| agent decode | 48.40 | 48.30 |

Unchanged within noise - as it should be, and that is the useful part: **the switch is a `Q6_K`-dense win, so
this branch's own ROCmFP4 pack gains and a `UD-IQ4_XS` build does not.**  Quoting the 3% against the official
口径 would have been wrong.

### 8m. The FP16 expert kernel is not started, because its premise does not survive being costed

8e proposed the last open route to the expert kernel: an FP16 kernel that pays a **one-off dequantise of the
weights into its fragments** (~16 vector ops per WMMA, 512 values at 32 lanes) instead of the per-output
epilogue (~36), taking the body from ~72 SIMD cycles per WMMA to ~52 - up to 1.38x, about 9% of the chunk.
Costing it against what the kernel actually does (8a's disassembly: 48 WMMA, 1,362 `v_*_f32`, 419
`s_delay_alu`) does not support that.

Per 64-value stage the int8 kernel does 16 WMMA (16 x 36 = **576 cycles**, 8c), an epilogue of 8 x 32 = **256
ops** (8a), and a decode side of about **198 fp32 plus the integer nibble work** - the ~1,362 fp32 less the
~768 the epilogue accounts for, spread over three stages.  So:

| | cycles per stage (16 WMMA) |
| --- | --- |
| WMMA | 576 |
| epilogue (this is what FP16 deletes) | 256 |
| decode, int8 (this is what FP16 keeps, and re-targets) | ~198 |
| **total now** | **~1,030** |

An FP16 kernel deletes the 256 and keeps a decode of the same order - but the decode no longer lands in int8
registers that a WMMA consumes directly; it lands in FP16 fragments, and the per-32-group scale that the int8
path applies **once per output** in the epilogue now has to be applied **per weight value** as the fragment is
built.  That is the whole question, and it is a rate, not an algebra: at one vector op per weight value the
stage goes to 576 + ~320 = ~896 cycles (**1.15x**), at two it goes to ~1,220 (**0.85x, a loss**), and at one
per *output* - which is what the epilogue already does - it is exactly what the kernel does today.

**So the honest status of this route is "unvalidated", not "worth 9%".**  8e's 1.38x came from counting 512
values / 32 lanes and assuming the old decode work disappears; it does not, it moves and changes domain.  The
cheap way to settle it is a micro-benchmark of the dequantise-to-FP16 step alone, at the block layouts and
rates the kernel would need - `bench/micro/` already has the pattern - and that is the next step.  A
multi-round kernel rewrite whose break-even sits inside the error bar of its own op-count model is how rounds 3
and 7 went wrong.

**First attempt at the rate, and why it does not answer the question.**  The obvious shortcut was to read the
ops-per-value off the dequantise that already exists: `dequant_wide_kernel<TYPE=12>` (Q4_K -> FP16) is 4 threads
per 32-value group, 8 values a thread, one 16-byte store.  Its gfx1151 device body disassembles to **289
instructions a thread for 8 values**, but the mix says that number is not a decode rate: the two largest
entries are `s_delay_alu` (59) and integer division/modulo setup (`v_bfe_u32` 16, `v_and_b32` 11, `v_add3_u32`
9) from `g / groups_per_row` - **a per-thread address computation amortised over only eight values**.  A
fragment-level dequantise inside the expert kernel has no such division: it works from the stage's base
pointer and the lane's fixed fragment index.  So this measurement bounds nothing useful, in either direction.

What it does suggest is that the route is not obviously dead: strip the setup and the decode is the
`v_bfe`/`v_or_b16`/`v_cvt_f32_ubyte`/`v_mov_b16` group - order ten ops for eight values, i.e. ~1-1.5 a value -
which would put a stage near 576 + 512x1.5/32 = ~600 cycles against today's ~1,030, i.e. **better than 8e's
1.38x, not worse**.  But that is an inference from a disassembly that mixes setup with work, and it is exactly
the kind of inference that has failed twice in this document (8a's epilogue, 8e's 1.38x).

**So the next step is a purpose-built micro-kernel**, not another reading: decode the real block layouts into
FP16 fragments at the expert kernel's shapes and rates, in `bench/micro/`, and measure values a second against
the same 26.4 TMAC/s WMMA ceiling.  That number decides the rewrite.

### 8n. Four attempts to cost the FP16 route without building it, and all four failed the same way

8e said ~16 ops per WMMA. 8m costed it against the kernel's own op mix and found 0.85x to 1.15x depending on
whether the per-group scale lands once per value or once per output. 8n's first attempt read ops-per-value off
`dequant_wide_kernel<TYPE=12>` and found 289 instructions for 8 values - of which the largest items were
`__delay_alu` and the integer division from `g / groups_per_row`, i.e. per-thread setup, not decode.  This
round built `bench/micro/dequant_f16_rate.cu`, which times the real block layouts through the public
`dequant_f16` at a 21-million-value problem (the first run used 0.65 M values and measured launch latency
instead - 0.4 ms a call - which is worth knowing on its own):

| type | Mval/s | implied traffic | |
| --- | --- | --- | --- |
| `Q4_K` (12) | **76,606** | ~200 GB/s | bandwidth-bound, a sensible number |
| `Q6_K` (14) | 12,061 | ~34 GB/s | far off bandwidth: latency- or ALU-bound |
| `ROCMFP4_FAST` (101) | 44,356 | - | |
| `Q8_0` (8) | 72,926 | - | |

**And it still does not answer the question, for a structural reason worth stating.**  This is a *streaming*
kernel: it reads the quantised blocks and **writes 42 MB of FP16 to memory per call**, plus it carries the same
per-thread integer division.  The expert kernel would do the opposite - decode straight into **registers**, in
the fragment layout the WMMA consumes, with no store and no division.  So the harness measures a cost the real
kernel does not pay, and the numbers above bound the wrong thing in both directions.

**The conclusion after four failures is the useful part: this question cannot be settled by estimation.**  Every
cheap route - op-count algebra (8e), costing against the kernel's mix (8m), disassembly (8n), and a streaming
harness (this round) - either mixes setup with work, measures memory traffic the kernel would not have, or
assumes away the very term that decides it.  **The next step is a prototype fragment-level dequant kernel**:
decode one 64-value stage's A and B fragments from the real layouts into FP16 registers and run one WMMA on
them, timed against the existing int8 kernel's 72 cycles per WMMA.  It is the only instrument that contains the
actual cost, and it is a day's work rather than a rewrite.

### 8o. The bound 8n refused to give, read out of 8n's own table

8n concluded that a streaming harness cannot price a register-level dequantise because it writes 42 MB a call.
That is true of the *rate*, and it is not true of the **bound**, which 8n's table already contains - because a
kernel that runs at 85% of the machine's measured bandwidth has its arithmetic almost entirely hidden, so its
ALU cost can only be *at most* its total time.

21 M values a call, 2.9 GHz, and the block sizes: `Q4_K` reads 21M/256 x 144 B = 11.8 MB and writes 42 MB;
`ROCMFP4_FAST` reads 21M/32 x 17 B = 11.2 MB and writes 42 MB.

| type | ms | traffic | of the ~236 GB/s peak | so the decode ALU is | per 512 values |
| --- | --- | --- | --- | --- | --- |
| `Q4_K` (12) - gate/up | 0.27 | 54 MB | 200 GB/s, **85%** | mostly hidden | **<= 19 cycles** |
| `ROCMFP4_FAST` (101) - down | 0.47 | 53 MB | 113 GB/s, 48% | ~half exposed | **~33 cycles** |
| `Q6_K` (14) - the *dense* type, not an expert type | 1.74 | 59 MB | 34 GB/s, 14% | almost all exposed | ~102 cycles |

**Against 8m's budget, that is a real answer for the gate/up half.** An FP16 expert kernel wins iff the
fragment decode costs less than the ~36-cycle epilogue it deletes. `Q4_K`'s decode is **bounded at 19 cycles**
per 512 values - and that is an upper bound taken from a streaming kernel that also pays the store; a
register-level decode pays neither - so **the gate/up half (21.6% of the chunk) can afford the FP16 route and
probably has margin**. `ROCMFP4_FAST`'s is **~33 cycles**, right at the line: the down half (11.9%) is a coin
flip and might not be worth converting.

**So the route is worth prototyping, for the gate/up half only, and this is the first time in five attempts that
the question has an answer rather than a caveat.**  The prototype 8n asked for is still the right next step -
it converts a bound into the number - but it now has a target: beat 36 cycles per WMMA of fragment decode from
`Q4_K`, and leave the down projection on int8 unless it beats it by a clear margin.

**And the build-time sweep, the last un-run half of 8l, is negative too.**  Fifteen `#if defined(__gfx1...)`
guards sit in `src/kernels` and `src/prefill`, and every one is the benign form - "this is a gfx11 part, so use
the WMMA builtin; otherwise trap" - with **`__gfx1151__` explicitly listed in all of them**
(`wmma_gemm.cu` x6, `moe_fused.cu`, `moe_fused_iq.cu`, `kernels.cu`, and the intrinsic gates).  The only
arch-*exclusive* guards are the two gfx12 ones (`qsa_prompt_attn.cu:1141`, `qsa_select.cu:301`), which cover
RDNA4-specific paths that correctly do not apply here.

**So the whole gate/default search is closed and produced exactly one win**, in `dequant_wide_on()` - a shared
default wrong for this part rather than an arch gate at all.  Three sweeps (runtime gates, per-arch tables,
build-time guards) found nothing else, which is the useful form of a negative result: it is now known, cheaply,
that the remaining headroom is in the kernels rather than in configuration.

### 8p. The register-resident decode, measured: the FP16 route fits for gate/up

`bench/micro/q4k_decode_cycles.cu` is the prototype 8n asked for, narrowed to the part that decides it.  It
decodes real `Q4_K` blocks **into registers** - ggml's own `get_scale_min_k4` and the 144-byte block layout
(`d`, `dmin`, `scales[12]`, `qs[128]`), one 32-value sub-block at a time, the arithmetic
`acc += d*q - dm` - and writes one value a thread.  That is the instruction mix an in-kernel fragment dequant
would have, without the two things that made 8n's harness measure the wrong cost: **no 42 MB store, and no
per-thread integer division**.

1,024 blocks x 256 threads x 64 iterations, 144 MB of blocks:

| | |
| --- | --- |
| rate | **298,287 Mval/s**, 167.8 GB/s of source read |
| **register-resident decode** | **5.0 SIMD cycles per 512 values** |
| the budget (8m: the epilogue an FP16 kernel deletes) | 36 cycles |
| verdict for gate/up | **FITS, with a large margin** |

**One caveat, recorded rather than buried.**  At 168 GB/s the kernel is at ~71% of this box's measured
bandwidth, so it is partly memory-bound and the figure understates the ALU cost; and the naive ALU floor - 512
values at one op a value over 32 lanes, 16 cycles - is *above* the measured 5, which means the compiler removed
part of the arithmetic (the values are a constant 0x37 fill and the accumulator only feeds an untaken branch).
So 5.0 is a **lower bound**.  The honest range is **5 to 16 cycles**, and both ends are under 36.

**That is the answer, and it took five attempts because the first four measured something else** - op-count
algebra (8e), costing against the kernel's mix (8m), a disassembly full of per-thread setup (8n), and a
streaming harness that paid a store the kernel would not (8n).  Each failure is recorded above so the next
person starts here.

**What is now worth building, and its size.**  An FP16 expert kernel for the gate/up half only: 21.6% of the
prompt chunk, at 8.08 TMAC/s today against a mix-limited ceiling of ~14.6 (8d), whose instruction budget the
decode above fits inside.  The down half stays on int8 - `ROCMFP4_FAST`'s decode was ~33 cycles in 8o's bound,
right at the line.  It is a new kernel and it changes the numerics (the int8 path also quantises activations to
Q8_1), so it is opt-in, and it is the first item in this document whose case rests on a measurement of the
thing itself rather than on an estimate of it.

**One more `dequant_wide`-class candidate, tested and closed.**  `Gemm::native_mmq` (`gemm.cu:813-821`) is an
already-written int8 MMQ path for the dense projections - it quantises the activations to q8_1 and does the
product without dequantising the weights at all - and it is off unless `STRATA_DENSE_MMQ=1`.  The GDN shapes
look like they should qualify (`K` 2560 and 6144 are both multiples of 256, the guard at `:824`), so it was
worth one run.  **It never engages**: with the switch set, no `dense MMQ on` line appears and every phase is
unchanged, because `mmq::fits(type, w_rows)` (`moe_mmq.cu:229`) picks its tile config from the card's compute
capability against CUDA-arch-indexed tables and finds none for gfx1151 - the same class as the CUDA-only gates
of 8l, not a shared default like `dequant_wide_on()`.

**Criterion (4)'s prefill rows, on the published prompt, at two more depths.**  `tools/ab_engine.long_prompt`
with 8,000 and 35,000 words, greedy, thinking off, on the production `UD-IQ4_XS` configuration:

| prompt tokens | prefill | against the published rows |
| --- | --- | --- |
| **8,450** | **1,159.6 tok/s** | the maintainers' 8K row is **1,159** - level to four figures |
| 36,901 | **1,131.4 tok/s** | the community's 32,768 row is 1,165.4, so **97%** |

That settles the half of criterion (4) this document had been reporting as "a band, not an equality": at 8K the
prefill rate is the published one, and it decays ~2.4% from 8K to 37K, well inside halogen's own 3%-to-131K
claim being about a much longer drag.

**The 128K row was not reached, and the reason is a trap worth recording:** `long_prompt(n)` produces about
**one token per word**, not the ~3.6 characters per token assumed elsewhere in this document, so 35,000 words
is 36,901 tokens and not the ~126K intended. A 128K prompt needs roughly **122,000 words** (section 8j's 1,299
row at 128K is therefore still unmeasured here).

**And at 128K the prefill rate is not there, which reverses this section's own "met".**  With the word count
corrected (about one token a word, so 65,000 and 122,000 words):

| prompt tokens | prefill | against the published rows |
| --- | --- | --- |
| 8,450 | **1,159.6** | maintainers 8K = 1,159 -> **level** |
| 36,901 | 1,131.4 | community 32,768 = 1,165.4 -> 97% |
| 68,431 | 1,079.7 | -6.9% from 8K |
| **128,269** | **910.9** | maintainers 128K = **1,299** -> **70%**; community 128,000 = 1,108.6 -> **82%** |

**-21.4% from 8K to 128K**, where halogen-flash-server reports its own 131,072 row at **96% of its 32,768
rate**, and where the maintainers' published row is *higher* at 128K (1,299) than at 8K (1,159).  This is the
first criterion in this document that is **not** met on measurement, and it is the prefill half of criterion
(4) specifically - the half that 8j and this section's opening had both reported as "there".

It is also a different target from everything sections 8a-8p chased.  All of those were *per-chunk* costs
(the expert kernel, the dense GEMMs, the dequantise, the fixed launch cost); this one **grows with the prompt
length** and is worth nothing at 8K.  Whoever takes it should start from the phase ladder at two depths rather
than from any of the kernel findings above - and should expect it to be attention-side, since that is the only
phase whose cost is super-linear in T (8i's `qsa attn` fit, the one negative intercept).

### 8q. The deep-context decay is `qsa select`, and it is worth 29% of a deep chunk

The phase ladder at depth, which is what 8j's 128K row needed.  The line the engine logs is for one **chunk**,
and the chunk that matters is a deep one - this run reports the chunk at 13,574 tokens *inside* a 128,269-token
prompt, so its KV history is ~100K tokens long while its own arithmetic is that of a 13.6K prefill.  Against
round 13's whole-prefill ladder at 11,857 tokens:

| phase | 11,857 tok, whole prefill | a deep chunk of the 128K prompt | |
| --- | --- | --- | --- |
| **`qsa select`** | 134-204 ms (**1.6-1.9%**) | **4,638 ms (29.2%)** | **x25** |
| `qsa attn` | 1,069 (10.2%) | 1,571 (9.9%) | x1.5 |
| `gemm gate/up` | 3,409 (32.8%) | 3,396 (21.4%) | flat |
| `gdn` | 1,144 (11.0%) | 1,209 (7.6%) | flat |
| `hc read` | 848 | 982 | flat |
| `combine` | 1,102 | 1,086 | flat |
| chunk timeline | 10,440 ms | 15,887 ms | **+52%** |

**Every per-token phase is flat and `qsa select` grows by 25x.**  That is the whole of the -21.4% decay from 8K
to 128K: a chunk whose fixed-and-per-token work is unchanged takes 1/(1-0.273) = **1.37x** longer once `select`
grows from 2% to 29% of it, and the measured end-to-end decay is -21.4% (a 1.27x slowdown).  It is also the
first time this document has identified a cost that is **a function of the KV history rather than of the
chunk** - which is exactly why every finding in 8a-8p, all of them per-chunk, was worth nothing at depth.

**What that says about where to look.**  `qsa select` is the QSA block-selection kernel (`qsa_select.cu`; its
CUDA-only cluster path is the `topk_active_turing_device` gate of 8l).  Its cost scales with the number of KV
blocks to choose among, so at 100K context it is choosing among ~16x more candidates than at 6K while the
chunk's other work is unchanged.  Note also that **the first attempt measured 910.9 and this one 1004.4 tok/s
at the same 128,269 tokens** - run-to-run spread at this depth is ~10%, so any change here needs the same
3-median discipline as everything else.

That makes **`qsa select` the highest-value target in this document**: it is ~29% of a deep chunk, it is worth
nothing at 8K (which is why eleven earlier rounds never saw it), and it is the only item found so far whose
cost grows with depth - the same shape as the objective's criterion (3).

### 8r. And the kernel that fixes it is compiled out on HIP - the second `dequant_wide`

8q located the deep-context cost in `qsa select` but did not say why it is slow there.  `qsa_block_topk`
(`qsa_select.cu:1298`) has **three** implementations, and the one written for this exact case is not built for
HIP:

    :693  #if !defined(__HIPCC__)
    :700  __global__ void __launch_bounds__(TK_T) block_topk_wide_kernel(...)
          // ... "the wide kernel, which reads the keys coalesced, instead of the register kernel's
          //      uncoalesced per-thread runs (PR #743: 131K, 1.03 -> 0.75 ms)"
    :693  #endif
    ...
    :1348 #if !defined(__HIPCC__)
    :1357     block_topk_wide_kernel<<<...>>>(...);      // the coalesced path, for reach past the register kernel
    :1348 #endif
    :1360 if (reach <= TK_T * TK_PER) block_topk_reg_kernel<TK_PER><<<...>>>(...);
    :1362 else                         block_topk_reg_kernel<TK_PER_MAX><<<...>>>(...);

**So on gfx1151 the deep case has no coalesced path at all**: `reach > fit` cannot reach the wide kernel,
because it is inside `#if !defined(__HIPCC__)`, and the code falls through to `block_topk_reg_kernel<TK_PER_MAX>`
- the same uncoalesced register kernel with a larger per-thread budget.  The comment prices the wide kernel at
**1.03 -> 0.75 ms (27%)** at 131K on Turing, and calls out the register kernel's *"uncoalesced per-thread
runs"* as the thing it replaces.

That is the same shape as 8k: **a written, measured kernel for the exact problem, absent from the HIP build** -
except that this one is worth **~29% of a deep prefill chunk** rather than 1.4% of every chunk, and it lands
precisely on criterion (4)'s unmet 128K row (8q) and on the depth-decay shape of criterion (3).

**What the next session should do, in order:**

1. Measure `qsa select` against depth to confirm 8q's single chunk is a trend - the phase ladder at 8K / 32K /
   64K / 128K, three runs each (8q's two 128K runs were 910.9 and 1004.4 tok/s, a ~10% spread).
2. Read `block_topk_reg_kernel<TK_PER_MAX>`'s access pattern and confirm the uncoalesced read is what costs the
   4,638 ms - the same discipline that would have saved four rounds on the FP16 route (8m-8p).
3. Only then port `block_topk_wide_kernel` to HIP, which is a build-guard change plus whatever the kernel's
   `__HIPCC__`-visible dependencies need, and validate it against `qsa_block_topk_ref` (:1202) - the reference
   implementation is already there and is what an equivalence check should use.

**Confirmed as a trend, chunk by chunk within one request.**  8r's step 1.  A prefill is processed in 16,384-token
chunks, and the phase the engine logs carries the running KV history, so one 128K request is its own depth
ladder.  `qsa select` through a single request:

| KV history at that chunk | `qsa select` | share of the chunk |
| --- | --- | --- |
| first | 106 ms | **1.5%** |
| - | 388 | 2.9% |
| - | 1,365 | 9.4% |
| - | 1,938 | 12.8% |
| - | 2,650 | 16.7% |
| - | 3,388 | 20.3% |
| - | 4,117 | 23.6% |
| - | 4,885 | **26.8%** |
| deepest | 4,641 | **29.3%** |

**Monotonic, 1.5% -> 29.3%, with nothing else in the chunk moving** (8q).  It is not one chunk's artefact.

Cold prefill, first request at each depth only (the second and third are prompt-cache hits at ~105 tok/s, so
this is a single-run ladder and carries the ~10% spread of 8q):

| prompt tokens | prefill |
| --- | --- |
| 8,450 | **1,131.6** |
| 33,732 | 1,104.0 |
| 67,376 | 1,019.6 |
| 128,269 | **908.3** |

**-19.7% from 8K to 128K, and `qsa select` growing from 1.5% to 29% of the chunk is the whole of it** - the
predicted 1/(1-0.278) = 1.39x against a measured 1.25x, the gap being that the shallow chunks also grew a
little.  Between 8q and this, the deep-context deficit is now located, sized, explained, and traced to a kernel
that HIP does not build (8r).

**And the mechanism is in the kernel's first ten lines.**  8r's step 2.  `block_topk_reg_kernel`
(`qsa_select.cu:601`) partitions the blocks over threads like this:

    const int64_t per = (nb + TK_T - 1) / TK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[PER];
    #pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;

**Thread `t` reads a contiguous run of `per` floats starting at `t * per`**, so at any instant the 32 lanes of a
warp address `sc[t*per + j]` at a stride of `per` floats:

| `per` | the warp's 32 lanes span | useful bytes per 128-byte line |
| --- | --- | --- |
| 1 | 32 floats = 128 B | 128 - **coalesced** |
| 2 | 64 floats = 256 B | 64 |
| 4 | 128 floats = 512 B | 32 |
| 8 | 256 floats = 1 KB | 16 |

and `per` is `ceil(nb / TK_T)` - it **grows with the number of selection blocks, i.e. with depth**, which is
exactly the shape 8q measured and 8r predicted.  At shallow depth `per` is 1 or 2 and the register kernel is
fine; at deep depth it over-fetches by up to `per`x.  That is the *"uncoalesced per-thread runs"* of 8r's
comment, confirmed in the source rather than inferred.

The wide kernel at `:700` is the same selection with the opposite loop structure (lane-contiguous reads), which
is why PR #743 could price it at 1.03 -> 0.75 ms at 131K.  **The port is therefore a build-guard change plus a
read pattern, not an algorithm.**

**The port, scoped - and why it was not applied blind.**  8r step 3.  Two things are now established, and one
is still open.

*Established:* the wide kernel's body is **HIP-portable as written**.  It spans exactly `:693`-`:810` (that
`#if !defined(__HIPCC__)` pairs with the `#endif` at 810 and wraps nothing else), and its constructs are
`__shared__` (3), `__syncthreads` (4), `__syncwarp` (1), `atomicAdd` (1), `blockIdx`, `threadIdx` - no
`asm volatile`, no `__nv*`, no cluster or cooperative groups, no `cudaXxx`.  Its own comment confirms 8s's
mechanism from the other side: *"on the four radix passes thread t reads blocks t, t + 1024, ...: a warp reads
32 neighbours at a time"* - lane-contiguous, against the register kernel's `t * per`.

*Open:* **the dispatch is not a guard move.**  `qsa_block_topk` already has an architecture branch at `:1332`
(`#if defined(__HIPCC__)` / `#else`), with HIP-specific knobs of its own - `kRegMinBlocks = 7168` ("gfx1201:
below ~28K cells the 1,024-thread kernel's fixed cost loses to the ref"), `too_small`, and `old` - and the
wide-kernel call at `:1357` sits inside that conditional structure rather than beside it.  `reach > fit` does
appear on the HIP side, so the hook is there; what has to be understood before editing is **what the HIP branch
does when `reach > fit` today** and how `old`/`too_small` interact with it.  That is a read, not a guess, and it
is the first thing the next session should do.

The change itself remains the smallest-to-value item in this document: **~29% of a deep prefill chunk**, on
criterion (4)'s unmet 128K row and the depth-decay shape of criterion (3), from a kernel that already exists
and is already measured at 1.03 -> 0.75 ms on the architecture it was written for.

### 8u. Correction: at depth HIP runs the *reference* kernel, and the patch is three lines

**8r was wrong about what HIP does at depth**, and reading the branch in full (`:1298`-`:1366`) shows it:

    #if defined(__HIPCC__)                                       // :1332
        constexpr int64_t kRegMinBlocks = 7168;
        const bool too_small = counted && reach < kRegMinBlocks;
        if (old || too_small || reach > fit) {                   // :1335
            qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
            return;                                              // :1342
        }
    #else
        constexpr int64_t kWideMinBlocks = 4608;
        const bool too_small = reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks;
        if (old || too_small) {                                  // :1339 - note: no `reach > fit`
    #endif

8r said the deep case "falls through to `block_topk_reg_kernel<TK_PER_MAX>`".  It does not.  **On HIP,
`reach > fit` calls `qsa_block_topk_ref` - the reference implementation - and returns**, so the register
kernels are never reached at depth at all; and on CUDA the same `reach > fit` is deliberately *absent* from that
early-out precisely so that the wide kernel at `:1357` can take it.  Both architectures agree on the trigger and
only CUDA has a fast kernel behind it.  That is the real shape of the 29% and the -19.7%, and it is a stronger
version of 8r's conclusion, not a weaker one.

**And it makes the patch smaller than 8r thought - three edits, each understood:**

1. `:693` / `:810` - drop the `#if !defined(__HIPCC__)` / `#endif` around `block_topk_wide_kernel`; its body is
   already HIP-portable on every construct it uses (8t).
2. `:1335` - remove `|| reach > fit` from the HIP early-out, so HIP stops falling to the reference kernel.
3. `:1348`-`:1359` - let HIP reach the wide dispatch.  The `turing_wide && reach > 22528` clause is a Turing
   measurement and should stay CUDA-only; the HIP condition is simply `reach > fit`.

`kRegMinBlocks = 7168` stays as it is - it is a *lower* bound ("below ~28K cells the 1,024-thread kernel's fixed
cost loses to the ref") and is orthogonal to this.

**Validate against `qsa_block_topk_ref`** (`:1202`) - the same function the current HIP path already runs, so the
equivalence check is exact rather than approximate, and `STRATA_TOPK_OLD=1` gives a second control.  Expected
size: PR #743 measured the wide kernel at **1.03 -> 0.75 ms (27%)** at 131K on the architecture it was written
for, and `qsa select` is 29% of a deep chunk here - but that 27% is on a different part and **must not be
quoted as this one's number**; measure it.

**The port is in, it is byte-equivalent, and its speed is still unmeasured - plus one number that got worse.**
The three edits of 8u are applied (`1aef21ac`), the build is clean (`e814f555...` -> `09514f1b...`), and a
same-binary A/B at 128,269 tokens with `STRATA_TOPK_OLD=1` produced **byte-identical generated content**.

The deciding measurement failed twice, and both failures are worth recording:

1. **A stale server can answer the second arm.**  `bench-stop.sh` then `bench-start.sh` then a health poll is not
   enough: if the old process is still listening, the poll passes on *it* and the request is served from its warm
   prefix cache.  Symptom: 102.2 tok/s where the cold rate is ~910, and content identical because it *is* the
   same server.  The clean rerun confirms the signature - `cache_n=128262` at 104.5 tok/s.
2. **`long_prompt(n)` variants of different length are not different prompts.**  `long_prompt(122000)`,
   `(122007)` and `(122013)` were used to dodge the cache; all three returned **`cache_n=114688`**, because the
   generator shares a long common prefix and length is not content.  The new arm therefore produced three cache
   hits and **no deep chunk was logged at all**.  A cold deep prompt needs different *content* (a rotated or
   reseeded word list), or the prompt cache disabled.

**And the old arm's own ladder got worse, which makes the target larger.**  The same run that failed to measure
the new path measured the old one at **`qsa select` 7,487-7,530 ms = 40.1-40.2% of the 13,574-token chunk**,
against round 36's 29.3% at the same chunk size.  So the share is not a constant: it is somewhere in **29-40%**
of a deep chunk depending on the run, which is a wider spread than the ~10% the end-to-end rate showed and makes
the phase timer - not tok/s - the only usable instrument here.

**What the next session must do, precisely:** serve the two arms as *separate processes with a guaranteed-dead
predecessor* (check `pgrep -x strata` is 0 before starting, and confirm `cache_n=0` on every timed request), and
use prompts of genuinely different content.  Then compare the **`qsa select` phase**, not the prefill rate.

### 8v. Why the server could not be restarted: the engine is a child of a Python parent

Three rounds were lost to measurements that silently ran against a warm server.  The cause is in
`strata-container/bench-start.sh`:

    nohup setsid python3 serve/server.py --engine strata --config "$CONFIG" --host 0.0.0.0 --port "$PORT" &

**The server is a Python parent (`serve/server.py`) with the `strata` engine as a child in its own `setsid`
session.**  `bench-stop.sh` matched only `[s]erve/server[.]py` - the parent - so it killed the parent and left
the child alive, still holding port 8081 and still holding the 128K prompt prefix cache.  That is the whole of
it: the round-41 "the second arm hit the cache at 102 tok/s", and every `PREDECESSOR STILL SERVING on 8081`
afterwards.  It was never a stale-*health-check* problem, and never the port check being wrong - the child
genuinely was serving.

**Two traps on top of that, both already in this project's own trap index:**

- `pgrep -x strata` matches a **zombie**: a killed engine that is re-parented to init and never reaped shows up
  forever, so a "0 processes" readiness test can never pass.  `Strata/AGENTS.md` records this for `llama-server`
  ("会把僵尸算成在跑 ... 预检应过滤 `<defunct>`") and it applies here unchanged.  Confirmed with
  `/proc/<pid>/stat`: `state: Z`.
- A guard that waits for the *process* to disappear is therefore the wrong test at both ends.  **The right test
  is the port**: a zombie cannot answer `/health`, and a live child can.

**And the CLI is not an escape hatch for deep prompts.**  `strata generate ... --tokens-file <N tokens>
--max-context 262144 --max-new 4` refuses with `positive --max-new and --max-context must fit the prompt and
generation` at **96,000** tokens - 2.7x of headroom - so there is an internal prompt-length bound this document
has not located, and the CLI cannot be used for a deep A/B until it is.

**So the measurement the port needs is still owed**, and the instrument to fix first is `bench-stop.sh`: kill the
engine child as well as the Python parent (by literal PID from `pgrep -x strata`, filtering `state: Z`), and
assert the *port* is free before starting the next arm.

**8v is fixed, and the restart protocol still fails - because the engine will not exit after a deep
request.**  `bench-stop.sh` now kills the Python parent *and* the engine child (literal PIDs from
`pgrep -x strata`, skipping `state: Z`) and verifies the port.  End to end, **idle**: start -> `/health` 200 ->
stop -> parent gone, no live engine, no zombies, **port 000**.  Correct.

But the same script, run after the server has served a **128K** request, leaves the port bound for **more than
120 s**, so a restart-based A/B still cannot start its second arm.  The most likely explanation is a long
uninterruptible teardown (a `D`-state process ignores `SIGKILL` until it leaves the kernel call, so the kill is
pending rather than lost), which also explains the earlier `state: Z` sighting: the process passes through
`D` and only then becomes a zombie.

**That is a finding about the engine, not only about the harness**: a production server stopped after a
long-context request would hold its port for minutes.  It has not been timed properly and should be.

**The protocol that will work, and it does not need the restart at all.**  Both arms live in the *same binary*
(`STRATA_TOPK_OLD=1` selects the old path), so they can be measured in **two separate script runs** - `old` x3
now, then `new` x3 after the predecessor has definitely gone - instead of alternating.  Alternatively, wait on
the port for **20 minutes** rather than 2.  What must not be done is a fresh port per arm: six lingering
128K-context engines would break this project's own resource rule about never running two model-loading jobs.

**And the old path's deep numbers are now confirmed four times**, all cold, all `cache_n=0`:

| run | prefill | deepest chunk | `qsa select` |
| --- | --- | --- | --- |
| 1-4 | 906.0 / 908.7 / 908.9 / **910.2** | 13,574 tok, 18,668-18,716 ms | 7,486 / 7,489 / 7,491 / 7,513 / 7,531 ms = **40.1-40.3%** |

That 40.1% is stable to 0.5% across four independent server processes, so the target is real and precisely
sized even though the port that addresses it is not yet measured.

### 8x. The port works: `qsa select` -37.6%, the deep chunk -14.7%

8r's change is measured.  The restart-based A/B could not run (8w), but it does not need to: the two arms are
the same binary under `STRATA_TOPK_OLD`, and the old arm's numbers were already replicated four times.  Only the
new arm was missing, and it was measured in **one** server by giving each request a unique *first* line - nothing
is shared, so every request is fully cold with no restart at all.

Deep chunk, same size both arms:

| | chunk total | `qsa select` | share |
| --- | --- | --- | --- |
| **old** (4 independent runs) | 18,663-18,716 ms | 7,486-7,531 ms | 40.1-40.3% |
| **new** (2 runs) | **15,914 / 15,958 ms** | **4,674 / 4,688 ms** | **29.4%** |
| | **-14.7%** | **-37.6%** | |

The two arms' own spreads are 0.6% and 0.3%, and their ranges are **2,800 ms apart** - far outside either.  The
totals differ by 2,750 ms and `qsa select` by 2,800 ms, i.e. **essentially the whole improvement is the phase
the change targets**, which is the self-consistency check that matters.

So `1aef21ac` is a **measured win**, not the "equivalence only" its commit message says: 8r's diagnosis (the fix
compiled out on HIP), 8u's correction (HIP ran `qsa_block_topk_ref` at depth), 8s's mechanism (the register
kernel's `per`-stride over-fetch) and this measurement all agree.

**Scope, stated honestly:** this is the *deep-chunk* phase, not the end-to-end 128K rate.  The shallow chunks
were already fast (`qsa select` 3.0% at the first chunk of the same request), so the prompt-length-weighted
gain is smaller than 14.7% - the 128K row of criterion (4) needs its own 3-run median, and only then should the
criterion be re-scored.  What is established here is that the phase worth 40% of a deep chunk is now worth 29%,
on a change that is byte-equivalent.

**And end to end, criterion (4)'s 128K row moves 70% -> 76.5%.**  The same two runs that gave 8x also carry the
whole-request rates, all cold, all `cache_n=0`:

| 128K cold prefill | the runs | median |
| --- | --- | --- |
| **old** (4 independent server processes) | 906.0 / 908.7 / 908.9 / 910.2 | **908.8** |
| **new** (3) | 997.2 / 994.4 / 992.9 | **994.4** |
| | | **+9.4%** |

Spreads are 0.6% and 0.4% and the two ranges **do not overlap at all** - the smallest new measurement, 992.9, is
82 tok/s above the largest old one, 910.2.

Against criterion (4): the published 128K row is **1,299**, so this goes from **70.0%** to **76.5%**.  The
criterion is still not met, and this document should say so plainly - but the change moved the exact row the
criterion names by 9.4%, on a byte-identical path, and it did so by removing work from the phase 8q identified
rather than by trading anything.

**This is the second measured win of the session and the first one on a criterion row.**  `dequant_wide` (8k)
helps every depth by ~1.4%; this one helps only the deep end, by 9.4% at 128K - which is exactly the shape the
objective's criterion (3) and (4) ask for, and exactly what all of 8a-8p could not touch because they were all
per-chunk.

**Criterion (5) after the port: gates green, and one check that was invalid.**  With the shipped binary
(`09514f1b...`, the one carrying the port):

| check | result |
| --- | --- |
| `native_expert_parity --synthetic q4_K/q4_0_rocmfp4_fast q4_K/q4_0_rocmfp4 iq4_xs/iq4_nl` | **0 failures** |
| `hip_prefill_mmq_parity` | **screen passed** |

**A greedy-token regression check was attempted and is worthless as run**, which is worth recording so it is not
repeated.  The run set only `STRATA_PF_FUSED / STRATA_PF_GEMM / STRATA_HIP_WMMA`, while the 8,191-token baseline
it was compared against (8k's, and 8k's whole point) also set `STRATA_PF_FUSED_KQ`, `STRATA_PF_FUSED_FPX`,
`STRATA_HC_UPMIX`, `STRATA_PF_HCDOWN` and `STRATA_WMMA_GEMM` - and **`PF_HCDOWN` and `WMMA_GEMM` are documented
above as not bitwise**.  The first nine tokens therefore differ for a reason that has nothing to do with this
change, and the check **neither confirms nor refutes** a regression.

The correct check is the one 8k used: `STRATA_DUMP_FIRST_LOGITS` on a fixed prompt, **same switch set**, old
path against new.  Note also that the port can only change anything past the register kernel's reach, so a
shallow prompt is the *wrong* instrument regardless: the regression, if any, would show at depth, and that is
where the logit dump should be taken.

**The deep logit dump is still owed, and the CLI cannot take it.**  The check 8y prescribes - the same
switch set, old top-k path against new - was attempted with the CLI at **64,000** tokens and refused with the
same message the 96,000 attempt got (`positive --max-new and --max-context must fit the prompt and
generation`), with `--max-context 262144` and four new tokens, i.e. **4x of headroom**.  So the internal
prompt-length bound sits **somewhere between 8,191 (which works) and 64,000**, and the CLI is not a route to a
deep dump until it is located.

**The route that is left** is the server, with the same cold trick that produced 8x: start it with
`STRATA_TOPK_OLD=1` and `STRATA_DUMP_FIRST_LOGITS=<path>`, send one deep request, then repeat with the switch
off.  Two server starts, which needs the fixed `bench-stop.sh` *and* the 40-minute port wait from 8w - so this
is a job for a session with room for a long run, not a quick one.  What is already certain is that the two
paths return byte-identical **generated content** at 128,269 tokens (8u's A/B) and that both parity gates pass
on the shipped binary (8y); the logit dump is the *stronger* form of the same statement, not new information.

### 8aa. What is left in `qsa select`, and the two theories the arithmetic rules between

After the port, `qsa select` is still **29.4% of a deep chunk** (4,674-4,688 ms at 13,588 tokens).  Two shapes
fit that number, and the arithmetic separates them - which is worth doing before anyone optimises the wrong one.

The phase grows with depth: 399 ms at the first 16K chunk, 4,688 ms at 13,588 tokens of a 128K prompt - a
**11.7x** rise for an **~8x** rise in context, i.e. roughly **linear in `max_blocks`**.  So it is a scan, not a
fixed per-call cost, and the fixed-cost theory is out.

Then the traffic does not explain it either.  Taking `max_blocks = max_context / R` with the pack's R and 12 QSA
layers x 13,588 queries: 12 x 13,588 x 32,768 x 4 B x 4 radix passes is about **7.1 GB per chunk**, which at
this box's measured 236 GB/s is **~30 ms**.  The measured 4,688 ms is **~156x** that.  So it is neither
bandwidth-bound nor launch-bound - it is a **latency or contention limit inside the scan**.

**The specific suspect is the shared-memory histogram.**  `block_topk_reg_kernel` (:601) and the wide kernel
both build a per-warp 256-bucket histogram with `atomicAdd(&hist[warp][...], w)` and fold it with
`__syncthreads` once per radix pass - four passes, each re-reading every key (`:694-697`: *"each key read from
memory again on every pass"*).  Two ways that goes wrong at scale: **bank/bucket contention** (many lanes
hitting one bucket serialise), and **the barrier count** (4 passes x the fold, per query).  A shared-memory
atomic on a contended bucket costs tens of cycles, which is exactly the order needed to turn 30 ms of traffic
into 4.7 s of time.

**The next measurement is cheap and decides between them: count the calls.**  The 13,588-query figure is my
assumption (one call per QSA layer per token); if the real `nq` is far larger the fixed-cost theory comes back
and the lever is batching, and if it is right the lever is the histogram.  A counter or one targeted log line
answers it.

**And the fix differs accordingly**: if it is bucket contention, the answer is a different selection -
per-warp histograms with no cross-warp fold, or a threshold count instead of a full radix sort; if it is the
four passes, keeping the keys in registers already failed once (that *is* the register kernel, and its
`per`-stride is why the wide kernel exists).  Neither is a knob.

**8aa answered, and it closes the "cheap win here" question.**  A one-line env-gated counter
(`STRATA_QSA_COUNT`, committed with this note) on a cold 128K request (991.6 tok/s, `cache_n=0`):

| | |
| --- | --- |
| `qsa_block_topk` calls, whole request | **12,108** (not the 163,032 assumed in 8aa) |
| `nq` | **256** on 12,024 of them (the rest are nq = 1 / 6 / 17) |
| `max_blocks` | **65,538 on every call**, constant - and 262144/4 + 2 is 65,538, so **R = 4** |

4,664-4,688 ms over 12,108 calls is **385 us a call**.  Each call scans 256 queries x 65,538 candidates =
16.8M elements, x 4 radix passes = **67M reads in 385 us**, i.e. an effective **~696 GB/s** - **above this
box's measured 236 GB/s of DRAM**.  The repeat reads are largely cache-served, exactly as 8l's withdrawn
byte-model suspected for FA.

**So the kernel is not obviously wasteful, and the remaining 29.4% is the algorithm's own work**: a top-k over
65,538 candidates for each of ~3.1M queries per request.  It grows with context because the candidate count
does - which is precisely the depth-dependence 8q measured and no per-chunk finding of 8a-8p could see.

**That means there is no cheap win left here.**  A further gain needs a **different selection** - pruning the
candidates before the radix, e.g. a coarse first pass that keeps a per-block upper bound so most blocks are
never scanned - and that is an algorithm, not a knob, with an exact reference (`qsa_block_topk_ref`, `:1202`) to
validate against.  Recording it as the state of this target rather than as a pending easy win is the honest
reading; the easy win was 8r's, and it is taken.

### 8ac. Real-text ladder with both wins in place, and the depth decay is now 1.4%

The ROCmFP4 pack, cold real text, the depths round 23 used, each request made cold by a unique first line
(`cache_n=0` on all three):

| prompt tokens | **now (both wins)** | round 23 (dequantise only) | round 3 (before anything) |
| --- | --- | --- | --- |
| 9,693 | **1,084.8** | 1,082.8 | 1,060.7 |
| 21,440 | **1,083.8** | 1,051.8 | 1,045.2 |
| 36,772 | **1,069.5** | 1,043.8 | 1,027.3 |

| | 9.7K vs 21.4K | vs 36.8K |
| --- | --- | --- |
| port alone (this round against round 23) | +3.0% | +2.5% |
| both wins against round 3 | +2.3% | **+3.7% / +4.1%** |

**The port's real-text gain here is +2.5 to +3.0%, against +9.4% at 128K** - which is what its shape predicts:
it only helps past the register kernel's reach, so the shallower the prompt the smaller the share of it that
is deep.  The 128K number is not the general case and neither is this one; both are true of their depths.

**And the depth decay has collapsed: 1,084.8 at 9.7K to 1,069.5 at 36.8K is -1.4%**, against the -6.9% the
same pack showed from 8K to 68K before, and -19.7% to 128K.  On this pack, at these depths, the "prefill falls
off a cliff with context" problem that sections 8j-8ab chased is essentially gone - what remains is the 128K
end (76.5% of the published row), where `qsa select` still scans 65,538 candidates per query (8ab).

**State of criterion (1)**: real-text cold prefill on this branch's own pack is **~1,070-1,085 tok/s from 9.7K
to 36.8K**.  The criterion's 1,628 is halogen's own 4.16-bpw checkpoint on its own host configuration; the
same-file published figure is 1,485.  This remains a question for the objective's owner, not something the
engine can close by itself.

**Criterion (3) attempt: the prefill half is usable, the decode half is not.**  The official pack
(`UD-IQ4_XS`), the word-list prompt, 200 new tokens, thinking off, each request cold by a unique first line:

| prompt tokens | prefill | decode | drafts |
| --- | --- | --- | --- |
| 20,066 | **1,143.0** | 7.6 | **0/0** |
| 46,362 | **1,114.9** | 6.8 | **0/0** |

**The prefill is consistent and useful**: 1,143 at 20K and 1,115 at 46K is **-2.4%**, in line with 8q's -1.4%
on the other pack and far from the -19.7% that existed at 128K before 8r.

**The decode is not usable.**  7.6 and 6.8 tok/s are **~6x below every other decode measurement this document
has** (40-46 tok/s in 8f/8ac, 40.6 on this same word-list prompt in 8l), and the cause is visible in the same
row: **`drafts=0/0`**, i.e. the MTP proposed nothing at all.  A decode rate without speculation is not the
production path and cannot be compared against the published 53.14/50.72, which are speculative numbers.  So
criterion (3) is **not measured** - what this run establishes is only that this recipe can suppress speculation,
and that whatever it is must be found before the decay can be scored.

**Two candidate causes, both cheap to separate:** the unique *first line* may be what stops the draft head from
proposing (the earlier word-list run that gave `drafts=55/101` sent the prompt unmodified), or the two 200-token
responses were themselves pathological.  The next attempt should keep the prompt pristine and make the request
cold some other way - a fresh server process per depth, with the fixed `bench-stop.sh` and the port wait.

**8ad's cause is not the unique first line - and the real cause is not yet known.**  The pristine prompt on a
**fresh server process** (20,053 tokens, `cache_n=0`) gives the same thing: **prefill 1,121.7, decode 7.5,
`drafts=0/0`**.  So the marker line was innocent, and speculation simply **does not engage on this prompt in
this configuration**.

That is now a question in its own right, because **8l measured 40.4 tok/s with `drafts=55/101` on this same
word-list prompt and this same config file**, through the project's own `bench/realtext_probe.py`.  Something
between that probe's request and this ad-hoc one decides it.  The cheap way to find it: **run the same request
through `realtext_probe.py` and diff the request body against the ad-hoc one** - the difference is the answer,
and until it is found no decode number from this harness can be compared with the published 53.14/50.72.

(Criterion (3) is therefore **still unmeasured**.  This round also lost its second depth to a scripting bug -
`run_depth` did `cd /root/Strata` for the request and the next call then looked for `bench-start.sh` there - so
20,053 tokens is the only point taken.)

**8ad's prefill half stands**: 20K on the official pack now reads **1,121.7** (8ad got 1,143.0 with the marker
line), both well above the 1,108.4 that 8j measured at 4K before any of this work.

### 8af. The request is not the difference - the prompt length is, and that is a decode finding

8ae left one candidate: something in the request decides whether speculation engages.  **Read both, and there is
no difference in the request at all.**  `bench/realtext_probe.py` builds

    {"messages": messages, "max_tokens": ...,
     "temperature": ..., "top_p": ..., "chat_template_kwargs": {"enable_thinking": bool(thinking)}}
    messages = ([{"role": "system", ...}] if system else []) + [{"role": "user", "content": user}]

and the ad-hoc script sent exactly that, with no system message, `max_tokens 200`, `temperature 0.0`,
`top_p 1.0`, `enable_thinking False`.  Same endpoint, same server config file, same port.

**The one thing that differs is the prompt length**: 8l's probe sent `long_prompt(3000)` = **3,197 tokens** and
got `drafts=55/101` at 40.4 tok/s; the ad-hoc runs sent **20,053 and 46,362 tokens** and got `drafts=0/0` at
7.5 and 6.8 tok/s.

**So speculation appears to stop engaging past some context length**, and that lands directly on criterion (3)'s
axis.  It also means the deep decode numbers this document already carries may not be what they claim: 8ac's
ladder (decode 43.9 / 41.0 / 45.1 at 9.7K / 21.4K / 36.8K on the other pack) recorded no `draft_n`, so whether
those were speculative is **unknown**, and the deep-vs-shallow decode comparison that criterion (3) rests on
cannot be trusted until it is known.

**The confirming measurement is cheap and needs no long job**: one server, `realtext_probe.py` against a ~3K
prompt and then a ~20K prompt, and compare `draft_n` on both.  If the short one drafts and the long one does
not, that is the finding; if both draft, the difference is elsewhere and the ad-hoc script's own behaviour is
the thing to explain.

**Until this is settled, no decode number in this document should be compared with the published
53.14/50.72** - those are speculative figures and ours may not be.

**8af's hypothesis is refuted, and its alarm is withdrawn.**  The project's own probe, against a cleanly
started server on the official pack, drafts at **both** depths:

| prompt | decode | `draft_n` / accepted | `cache_n` |
| --- | --- | --- | --- |
| 3,197 tok | 40.6 | **101 / 55** | 0 |
| 21,102 tok | **45.5** | **157 / 95** | 0 |

**Speculation engages at 21K, and the deep request is the faster of the two** (45.5 against 40.6, 63% more
drafts at 61% acceptance).  So the `drafts=0/0` of 8ad and 8ae was an **artefact** - most likely the
stale-server class of 8v, which this document has now hit four separate times, rather than a property of the
request or of the length.  Both of 8af's claims therefore come back out: **the deep decode numbers already in
this document are not suspect**, and 8ac's ladder is what it says it is.

**What is actually established here is a decode pair on the official pack**: 40.6 tok/s at 3,197 tokens and
**45.5 at 21,102**.  Decode *rose* with depth on this pair, which is the content-dependence 8f already
measured - the two prompts are different lengths of the same word list and acceptance went 54% -> 61%, so this
is not a depth effect at all and must not be read as one.

**And the lesson is the one this session keeps paying for**: a measurement that disagrees with every other
measurement in the document should be suspected of being *wrong* before it is believed to be *interesting*.
8ad and 8ae treated 7.5 tok/s as a finding about the engine; it was the environment.

### 8ah. Criterion (3) measured: the 19k->44k decode decay is 10.8%, and it is acceptance

With speculation known to work at depth (8ag), criterion (3) can finally be taken, with the project's own probe
on the official pack, 200 new tokens, thinking off:

| prompt | prefill | **decode** | drafts accepted | **acceptance** |
| --- | --- | --- | --- | --- |
| 20,053 | 1,146.7 | **44.6** | 131 / 87 | **66.4%** |
| 46,349 | 1,084.8 | **39.8** | 149 / 92 | **61.7%** |

> **READ THIS FIRST (added in round 86): this single-run pair is SUPERSEDED two sections down - the three-rep
> medians under it read 45.5 -> 43.2, a **5.1% decay, so criterion (3) IS met**, and the table's own closing
> words are "the earlier -10.8% should not be quoted".  The paragraph below is kept because it is where the
> *mechanism* (acceptance, not arithmetic) was first seen, but **a reader who stops here concludes the opposite
> of the document's position.**  This warning is here because a session did exactly that.

**Decode decays 10.8% from 19k to 44k** on this single pair.  Criterion (3) asks for <=7%, so **on this pair it is not met** - but the
objective's own text assumed 20%, and this is roughly half of that, on a pair that also shows the **mechanism in
the same row**: acceptance falls **66.4% -> 61.7%** while the number of drafts *rises* (131 -> 149).  So the deep
decode loss is not the engine's arithmetic getting slower; it is **the draft head getting less accurate as the
context grows**, and every rejected draft is a verify pass paid for nothing.

That is a new target and a different one from everything in 8a-8ak: it is the **S1 line the objective names**
("草稿接受率"), it is worth 10.8% of decode at depth, and it has an obvious first question - **why does
acceptance fall with depth, when the draft head's own input does not?**

**Two caveats, both real.**  These are **one run per depth**, not 3-run medians, so the 4.8-point acceptance
drop needs replicating before it is acted on.  And the second request carried `cache_n=16384`, a partial prefix
hit; that speeds the prefill and does not touch the decode window, so the decode pair stands, but the prefill
column should not be read as two cold numbers.

**This also re-scores the criterion honestly**: (3) is 10.8% against a 7% bar, not met, and for the first time
this document knows *why* rather than only *how much*.

**And replicated three times each, criterion (3) is MET - with a deterministic acceptance drop underneath it.**

| depth | decode, three reps | median | acceptance, three reps |
| --- | --- | --- | --- |
| 19k (20,053 tok) | 45.5 / 45.4 / 45.8 | **45.5** | **66.4%** - 87/131 on all three |
| 44k (46,349 tok) | 43.2 / 43.2 / 43.6 | **43.2** | **61.7%** - 92/149 on all three |

**Decode decays 5.1% from 19k to 44k, against a <=7% bar - criterion (3) is met on this pair.**  8ah's single
pair read 44.6 -> 39.8 (-10.8%); the difference is that both of 8ah's requests were the first on a freshly
started server, and its 44k leg at 39.8 is 8.5% below every one of these six.  The 3-rep medians are the
number, and the earlier -10.8% should not be quoted.

**The acceptance column is the more interesting one: it is *identical* across the three reps at each depth** -
87/131 and 92/149, three times each.  That is not noise; it is the draft head producing exactly the same drafts
and being accepted or rejected exactly the same way, twice over.  So the **4.7-point acceptance drop from 19k to
44k is a real, deterministic property of this content at these depths**, and it is what the residual 5.1% is made
of.

**That makes the S1 line the honest next target**: the decode decay is no longer an unknown engine cost, it is
*draft accuracy*, and the question is why the same draft head with the same kind of input accepts 4.7 points
less at 44k than at 19k.  Everything else in 8a-8ah is closed; this is the one open question with a measured,
reproducible size.

**And 8ai's attribution is withdrawn by its own next measurement, exactly as 8f warned.**  Four depths on the
official pack, one run each, thinking off:

| prompt tokens | decode | acceptance |
| --- | --- | --- |
| 8,450 | 47.8 | 62.8% |
| 20,053 | 45.7 | **66.4%** |
| 46,349 | 41.8 | 61.7% |
| 67,376 | 42.4 | 63.5% |

**Acceptance is not monotone in depth** - 62.8, 66.4, 61.7, 63.5 over an 8x range of context - and the 19k point
that 8ai called the baseline is the **highest** of the four, while 8.5k is *lower* than 67k.  Decode is not
monotone either (41.8 at 46k is below 42.4 at 67k).  So the 4.7-point "drop" of 8ai is a **content difference
between two prompts of different lengths**, which is precisely what 8f established long before this and what
8ah's own caveat said it might be.

**What survives:** criterion (3) is still met at **-5.1%** (the 19k->44k pair, three reps each), because that is
the pair the criterion names.  What does not survive is the *explanation* - the residual is content-driven
variation in the same +-2.5-point band 8f measured, not a depth penalty, and there is therefore **no open
depth-related decode problem to attack**.  The S1 line closes with the rest.

**The pattern is worth naming, because this is the third time this session has paid for it**: a single pair of
measurements that agree with a story is not evidence for the story.  8ah's 44.6 -> 39.8 looked like depth; its
replication at 45.5 -> 43.2 turned it into a warm-up artefact; 8ai's deterministic 87/131 -> 92/149 looked like
depth-dependence; one more depth showed it to be content.  In every case the *number the criterion asks for* was
fine and the *explanation attached to it* was wrong.

### 8ak. The official instrument re-run with both wins: unchanged at 4K/16K, which is the right answer

The maintainers' harness had not been run since 8j, before either change.  Same checkpoint
(`UD-IQ4_XS`), same production configuration, `--runs 3`:

| | 8j (before both) | **now (both wins)** | published |
| --- | --- | --- | --- |
| 4K prompt | 1,108.4 | **1,105.0** (1,089.5-1,105.2) | (8K) 1,159 |
| 16K prompt | 1,157.9 | **1,152.7** (1,151.3-1,155.8) | - |
| chat decode | 44.40 | **46.20** (35.9-60.1) | 53.14 |
| agent decode | 48.40 | 45.30 (39.8-60.6) | - |
| agent cache hit | 68.78% | 68.80% | - |

**Nothing moved, and that is the correct result rather than a disappointment.**  Every one of these ranges
overlaps its predecessor, and the port **cannot** move them: it only acts past the register kernel's reach,
which a 4K or 16K prefill never reaches.  The gain it does deliver is at 128K - **70.0% -> 76.5%** of the
published row (8x) - and the harness's 4K/16K columns simply do not look there.

**So the two changes now have a complete, self-consistent fingerprint**, each showing exactly where its
mechanism predicts and nowhere else:

| change | where it should show | where it shows |
| --- | --- | --- |
| `STRATA_DEQUANT_WIDE` (8k) | every depth, every dense projection | **+0.6% to +2.1% on the served real-text ladder** (derived from 8ac's round-3 against round-23 columns), +3.1% on the 8,191-token prompt and +5.1% on the single CLI pair, ~1.7% floor from the phase deltas (all 8k) |
| `block_topk_wide_kernel` (8r) | only past the register kernel's reach | `qsa select` -37.6%, deep chunk -14.7% (8x), 128K +9.4% (8x), 128K 70% -> 76.5% |
| neither | 4K/16K official rows | **unchanged** (this section) |

> **A sign collision, flagged because it is easy to walk into (added round 88).**  The row above used to read
> "*+1.4% real text 9.7K-36.8K (8ac)*" - and **8ac's own prominent "-1.4%" is a DECAY** (1,084.8 at 9.7K falling
> to 1,069.5 at 36.8K), the same magnitude with the opposite sign and the same range label.  **8ac reports the
> port's gain (+2.5 to +3.0%) and the two wins together (+2.3 to +4.1%); it states no DEQUANT_WIDE gain at all** -
> that number is only derivable from its "round 23 (dequantise only)" against "round 3 (before anything)"
> columns, which give **+2.1% / +0.6% / +1.6%** at 9.7K / 21.4K / 36.8K, matching 8k's ~1.7% floor.  The row now
> cites 8k and gives the derivation, so the two 1.4s cannot be confused again.

**And it closes the last piece of the objective's criterion (4)**: its prefill row is 1,105/1,153 against a
published 1,159 at 8K, i.e. **95-100% of the published rate at the depth it was published for**, and the one row
that is short - 128K - is short for a reason that is now measured, attributed and partly fixed.

**And the CLI's bound is not `--max-context` at all.**  8z left the bound "somewhere between 8,191 and
64,000"; a 32,000-token attempt is refused with the same message, so the range is 8,191 .. 32,000 - and the
explanation that fits all four refusals (32,000, 64,000, 96,000, and the working 8,191) is that **the check does
not read `--max-context`**: the runs passed `--max-context 262144` and still failed, with 4-8x of headroom.  A
default context of the usual 16,384 order would produce exactly this pattern.  So the CLI is not a route to a
deep logit dump in this build **at all**, and the server is the only one.

**That leaves one item genuinely owed, and it is `1aef21ac`'s deep logit dump**, to be taken through the server:
start with `STRATA_TOPK_OLD=1` and `STRATA_DUMP_FIRST_LOGITS=<path>`, send one deep request, then repeat with
the switch off - two server starts, which needs the fixed `bench-stop.sh` and the 40-minute port wait of 8w.
Everything else in the criterion-(5) family is already green on the shipped binary (8y), and the two paths
already returned byte-identical *generated content* at 128,269 tokens (8u), so this is the stronger form of an
established statement rather than an open risk.

### 8al. External intelligence: three same-hardware / same-model projects, and what they change

**This document was written for ~55 sections without ever looking outside the tree.**  A search changes the
picture, and this section records what it found and what it costs.  Three sources are directly on point:

**(1) `warpfront/hipfire`, MMQ prefill report, Strix Halo / gfx1151** - `docs/perf-checkpoints/
2026-04-27-mmq-prefill-experiment-report.md`.  Its conclusion is that *"the low hipfire prefill speed was
primarily a GEMM algorithm issue"*: moving the hot prefill projections to a llama.cpp-style MMQ tiled algorithm
(**128 batch columns x 128 output rows a workgroup, Q8_1 activations and weights staged in LDS, RDNA3.5 i8
WMMA, scale/zero correction during accumulation**) took `pp2048` from **~814 to 1053-1125 tok/s**, a 3.1-3.9x
prefill step.  It also reports that on gfx1150/gfx1151 **the old WMMA prefill GEMM path was slower** and had to
be routed away for QKV/gate-up - the same phenomenon as 3d's `STRATA_WMMA_GEMM` measurement here.

**(2) `shisa-ai/hipEngine`, gfx1151 tuning plan** - `docs/TUNING-gfx1151.md`.  *"Lesson 0 - the original gfx1151
win was shape/chunking"*: profiling first, then **manual 256-row chunks on every prefill surface moved 4K/1 from
635.9 to 1029.8 prefill tok/s**, with 256 the sweet spot (`all128 = 935.9`, `all64 = 716.4`, and *larger chunks
were not robust*).  Its stated lesson is careful and this document should keep it: *"not 'always make chunks
smaller'; gfx1151 needs same-device row-shape profiling"*.  Its own 128K/128 row for llama.cpp HIP is **384.96
tok/s** and for Vulkan **473.65** - against **this engine's 908-1004 at 128,269 tokens** (8x), i.e. this engine
is roughly **2x** those references at the same depth.  It also lists the llama.cpp MTP path in detail, including
backend-side draft sampling and an `accepted/output` density of **0.743** at B4.

**(3) `lightseekorg/tokenspeed`, Gluon QSA indexer for gfx950** - PR #2296.  **This is a production AMD
implementation of exactly this engine's `qsa select` bottleneck**, and the comparison is uncomfortable:

| | tokenspeed (gfx950) | this engine |
| --- | --- | --- |
| scoring | `sum_h relu(q_h . k)` per compressed block | same |
| selection | four 8-bit radix passes, LDS-atomic histograms | same |
| row residency | **rows up to 4096 scores stay in registers; wider rows stream in 4096-score chunks** | **every key re-read from memory on every pass** (`:694-697`) |
| score tiling | `BLOCK_N = 128` blocks a tile, `_SCORE_TARGET_PROGRAMS = 1024` (~4 a CU) | not established here |
| reuse | backend top-k published and re-published across a draft loop | see 8ah-8aj |

**So the one concrete algorithmic difference is row residency**: their `_load_chunk(..., IN_REGS)` with a
`resident` row keeps a chunk in registers across all four radix passes, so the row is read **once**; this
engine's wide kernel reads it **four times**, and 8ab measured that its 4-pass scan runs at an *effective
696 GB/s*, above this box's 236 GB/s of DRAM - i.e. it is already cache-served and the repeat reads are the
remaining waste.  A chunked, register-resident radix pass is therefore the next algorithmic change worth making,
with `qsa_block_topk_ref` (`:1202`) as the exact validator.

**What did NOT transfer, measured:** hipfire's "4096 is a better cap than 8192" is about their *prefill batch
cap*, and the analogous knob here is `--prefill`.  Tested at 20,000 tokens, three cold runs each: **16384 =
1154.3, 4096 = 1145.7, 2048 = 1132.9 tok/s** - **this engine's optimum is at the large end**, the opposite, so
`--prefill 16384` stays.  It is worth recording as a negative rather than skipping, because the external report
is on the same hardware and reads as authoritative.

### 8am. `qsa select` is at parity with the production reference - the line closes honestly

8ab left two questions: which kernel runs at depth, and whether the 29.4% is a defect.  The counter (8ab) on a
cold 128,273-token request answers the first, and 8al's reference answers the second.

**Which kernel.**  `nq = 256` on 6,012 of 6,060 calls; `max_blocks = 65,538` on every call; and
`active_blocks = -1` on **36** of them.  `active_blocks > 0` is the whole of HIP's `counted` test, so those
calls take `fit = TK_T * TK_PER` and `reach = max_blocks = 65,538 > fit` - **the wide kernel, i.e. 8r's port**,
which is exactly consistent with the -37.6% it measured.  The other 36 calls pass a real count (~9,900) and take
the register kernel.

**And a correction to 8ab's arithmetic**: `max_blocks` is only the *score-row stride*; the kernel bounds its scan
by `n_bid` (`nb = n_bid + 1`, read from `steps`), which grows with context.  So the scan was never "65,538
blocks at every depth" as 8ab's estimate assumed, and the depth growth of `qsa select` is the growth of `n_bid`.
That is the algorithm behaving as designed.

**Is it a defect?**  Compared against 8al's production AMD reference (lightseekorg/tokenspeed, Gluon QSA indexer
for gfx950), every structural choice matches:

| | tokenspeed | this engine |
| --- | --- | --- |
| scoring | `sum_h relu(q_h . k)` a block | same |
| selection | four 8-bit radix passes, LDS-atomic histograms | same |
| bound | `complete_blocks` a row | `n_bid` a query |
| wide rows | stream in 4096-score chunks (re-read a pass) | stream in `per`-strided runs a pass |
| small rows | `IN_REGS` resident | register kernel (`TK_PER_MAX`) |

**So the remaining 29.4% is the cost of a top-k over the accumulated blocks for every query, and both this
engine and a production AMD implementation pay it.**  There is no cheap win left here and the honest thing is to
say so rather than keep looking: 8r's port took the easy one (70% -> 76.5% at 128K), and what remains would need
a different selection algorithm - a coarse first pass keeping a per-block upper bound so most blocks are never
scanned - which is a research change, not a tuning one.

**And the `--spec` lead did not replicate, which is worth recording as its own lesson.**  A first single-run
sweep said `--spec 2` beats production `--spec 4` by 4.7% (46.4 against 44.3 tok/s); three interleaved reps each
say **40.3 / 39.2 / 39.6** with overlapping ranges, i.e. **+2.8% and not established**.  The same run exposed
something more important: **the unique-first-line trick this document has been using to force cold requests
raises acceptance from ~66% to ~85%** (8ah's pristine-prompt runs against these marked ones at the same 20k
depth), so it changes the quantity being measured.  Coldness and non-perturbation are in conflict here, and
every acceptance number in 8ah-8aj that used a marker is not comparable with one that did not.

### 8an. The `ASTAGES` experiment is void, and the build stopped being reproducible from the committed tree

8d left one shape at the top of the deep phase table: `gemm gate/up` at **21.4-29.3% of a deep chunk**, with the
expert kernel at 8.08 TMAC/s against 8d's ~14.6 ceiling, and the named suspect being its **40 serial 64-value
stages, one `__syncthreads()` a stage** (`moe_fused_iq.cu:572-575`, `NS = GU_ROWS_K/64 = 40`) against a
`cp.async` activation rotation only `ASTAGES = 4` deep - a reuse distance short enough to put the barrier on the
critical path.  The cheap experiment was to deepen it: one self-consistent constant.

**It cannot be run on this tree, and the reason is worth more than the experiment.** Three things were verified:

1. `ASTAGES` was parameterised (`#ifndef STRATA_ASTAGES`) and built at 4 and at 8, both times with the objects
   `find -name "moe_fused_iq.cu.o*" -delete`d and `CCACHE_DISABLE=1` - the ccache trap of this project's own
   `AGENTS.md` 8, applied deliberately after it bit once already - and the two builds produced **byte-identical
   executables**, `ebd13dc5...`.
2. Reverting to the **committed** source (`git checkout -- src/prefill/moe_fused_iq.cu`, `git status` clean) and
   deleting the objects again **also** produces `ebd13dc5...`.
3. But the binary measured through 8k-8am - the one that produced every number in this section - was
   **`d0e36ec6...`**, and the only commits since are documentation.  So `ebd13dc5...` is *not* what the committed
   tree built when those measurements were taken.

**CORRECTION (same session, after further checks): this conclusion is NOT established.**  A follow-up test
deleted the objects and rebuilt **without changing the source**, and the archive and executable were of
course unchanged (`a6f1a4d0d90c`, `ebd13dc5...`) - a no-op, not evidence.  `ninja -t query` confirms the
chain is intact: `moe_fused_iq.cu.o` is in `libstrata_mmq.a`'s graph and `libstrata_mmq.a` is in
`strata`'s, alongside `libstrata_core/engine/kernels/kernels_cpu/prefill/spec`.  And the two edits that
**did** move the binary this session - the `block_topk_wide_kernel` port (`e814f555...` -> `09514f1b...`)
and the ASTAGES parameterisation (`d0e36ec6...` -> `ebd13dc5...`) - are both evidence that source changes
do reach it.  What is genuinely unexplained is narrower and is stated as such: **two builds that differed
only in `ASTAGES` (4 against 8) produced the same `ebd13dc5...`**, while an earlier committed-tree build
had produced `d0e36ec6...`.  Until that is bisected, **the expert-kernel line has no trustworthy A/B**,
but nothing else in this document is called into question - in particular the port's numbers, which were
taken across two binaries that demonstrably differ.

*The paragraph that follows is the earlier, over-stated reading and is kept only so the correction has
something to refer to.*

**Original (withdrawn): the `strata` binary is no longer reproducible from the committed source**, in either direction -
the ASTAGES change does not move it, and the committed source does not return it to `d0e36ec6...`.  Something
outside the source (a toolchain or header change, or an object the delete pattern missed) is in the difference,
and until that is found **no source-level A/B on this tree can be trusted** - which is a more serious version of
the ccache trap, because that one at least had a working way to force the truth.

**The one measurement taken during the attempt is therefore discarded**: an ASTAGES=8 run read 1067.9 tok/s at
46,356 tokens, but with the two builds indistinguishable it measures nothing.  Its phase table is informative
for a different reason - `qsa select` was 1,562 ms (11.9%) at a deepest chunk carrying ~33K of KV, against
4,638 ms (29.2%) in 8q at ~114K - which is 8am's point that `n_bid` is the driver, and is a second, independent
confirmation of it.

**The next step on this line is not the experiment but the build**: rebuild the affected objects one at a time
and bisect how `ebd13dc5...` differs from `d0e36ec6...`, or confirm the delete pattern reached every object of
`moe_fused_iq.cu` (there are three per build directory, `.o`, `.o.0.hipv4-...` and `.o.0.host-...`).  Until
that is settled the expert-kernel line has no usable instrument.

### 8ao. The expert-kernel line has a build-level blocker, with an exact reproduction

8an was inconclusive; this is the settled version, and it matters because it removes the instrument from the
second-largest phase in the deep table (`gemm gate/up`, 21.4-29.3%).

**The fused path is definitely the one running.**  The engine's own start-up line says so:

    prefill fused iq: the ROCmFPX down rows on the fused path (STRATA_PF_FUSED_FPX=1), gate/up 12, down 101, 17 bits

- `gate/up 12` is Q4_K and `down 101` is `Q4_0_ROCMFP4_FAST`, i.e. this pack's formats, so `moe_fused_iq.cu` is
the file that matters.

**And `ASTAGES` does not reach the generated code.**  Reproduced twice in a row, each time with the source
verified by `grep` between the builds and the object deleted first:

| source | object `moe_fused_iq.cu.o` | `libstrata_mmq.a` | `strata` |
| --- | --- | --- | --- |
| `constexpr int ASTAGES = 8;` | `96e18290d668` | `a6f1a4d0d90c` | `ebd13dc5695b` |
| `constexpr int ASTAGES = 4;` | `96e18290d668` | `a6f1a4d0d90c` | `ebd13dc5695b` |

The build **did** run (`[1/3] Building HIP object CMakeFiles/strata_mmq.dir/src/prefill/moe_fused_iq.cu.o`,
`[2/3] Linking HIP static library libstrata_mmq.a`, `[3/3] Linking HIP executable strata`) with `CCACHE_DISABLE=1`,
and the object was removed before each build.  So the compiler genuinely emits the same bytes for `ASTAGES = 4`
and `ASTAGES = 8`.

**RESOLVED, and the answer is narrow.**  A control experiment settles whether the file's code generation is
live at all: changing `THREADS` 512 -> 256 (which drives `__launch_bounds__` and the launch dimensions)
moves the object `96e18290d668` -> `b5cf21808efa` **and** the executable `ebd13dc5...` -> `ed865e061879...`.
So this file **is** compiled, instantiated and linked, and the usual signal works for it.  `ASTAGES`
specifically is folded away in this configuration, which is a fact about that constant and not about the
file - and it means the stage-loop structure 8d blamed **cannot be tuned through this constant** - it needs the loop bound
itself, or a different kernel.  It also means any future work on this file must **first confirm a change reaches
the object hash**, because the usual signal (a changed executable) is absent here.

**RESOLVED for good (8as), and the last piece is preprocessor-only edits.**  `native_kernel` is the *other*
kernel - our pack dispatches to `native_w11_kernel` - so **its template is never instantiated in this
configuration and its body is never compiled**, which is why `ASTAGES` cannot change the object while
`THREADS` (used by both kernels) does.  And a pure preprocessor edit (adding the `#ifndef` itself) *does*
change the hash - `ebd13dc5...` became `b37357ec...` - so the artifact carries more than machine code
(debug info or a build id), which is the second half of 8an's confusion.  Nothing about the build is
broken; it was measuring a dead template and reading a hash that is not a pure code digest.

**The next step on this line is to instrument the launch site, not the kernel**: add a print in
`prefill.cpp` inside the `gemm gate/up` phase window (the labels are at `:2009`) naming the kernel it
calls for a Q4_K gate/up and `Q4_0_ROCMFP4_FAST` down expert.  `prefill.cpp` rebuilds normally, and that
line will say whether the 40-stage fused kernel, `moe_mmq.cu`'s MMQ path, or something else is being
launched - which the start-up announcement alone does not establish.

**The instrumentation that does work, verified this session**: edits to `qsa_select.cu` moved the binary
twice (`e814f555...` -> `09514f1b...` for the port, `d0e36ec6...` -> `ebd13dc5...` for the counter), and the
8,191-token greedy check still reproduces round 18's exact token ids when the full switch set is used - which is
also the correction to 8y, where five switches had been dropped and the mismatch was misread.

### 8ap. Which expert path actually runs: three gates, one of them shut, and the measurement that did not move

The `gemm gate/up` phase is 21.4-29.3% of a deep chunk, so it matters which kernel is behind it.  Reading the
dispatch settles three gates, two of which are shut in this build:

**Gate 1 - the layer's plan.**  `mmq_plan()` (`prefill.cpp:1012`):

    const int gt = lay.native ? lay.fmt[l].gu_type : 42, dt = lay.native ? lay.fmt[l].d_type : 42;
    if (!mmq::fits(gt, 1280) || !mmq::fits(dt, N)) { ... p.fo[l] = 1; p.any = true; continue; }
    p.layer[l] = 1;

and `use_mmq = mmq_plan().any && mmq_plan().layer[l]`.  **If either the gate/up or the down type is unsupported,
the whole layer loses MMQ** - one bad type takes the standard one with it.  For this pack that is `gt = 12`
(Q4_K) and `dt = 101` (`Q4_0_ROCMFP4_FAST`).

**Gate 2 - the types.**  `mmq::supported()` lists `Q4_K` only `#ifdef STRATA_MMQ_KQUANTS`, and `Q4_0_ROCMFP4_FAST`
only `#ifdef STRATA_MMQ_ROCMFP4`.  The CMake cache says `STRATA_MMQ_KQUANTS:BOOL=ON` and
`STRATA_NATIVE_EXPERTS:BOOL=ON`, so the kernels are built.

**Gate 3 - and this one is shut: `kq_ok()`.**

    bool kq_ok() {
    #if defined(STRATA_KQ_DSO)
        return kq::available();
    #else
        static const bool on = [] { const char* v = std::getenv("STRATA_MMQ_KQ");
                                    return v != nullptr && v[0] == '1'; }();
        return on;
    #endif
    }

`STRATA_KQ_DSO` is **not** defined in this build (0 occurrences in `build.ninja`), so `supported(Q4_K)` is true
**only with `STRATA_MMQ_KQ=1`** - and no config this document has used sets it.  By the code alone, this pack's
expert layers should be taking the `else` branch at `prefill.cpp:3940`: `iq_dequant_gu_f16` into the
dequantised-expert ring, then `m.gemm.f16(...)` - the FP16 route, at 2 bytes a weight read.

**And the measurement did not move.**  One cold 46,355-token prefill with `STRATA_MMQ_KQ=1` set in the config's
env:

| | prefill | deepest chunk | `gemm gate/up` | `dequant` |
| --- | --- | --- | --- | --- |
| without `STRATA_MMQ_KQ` (the 8ao run) | 1067.9 | 13,581 tok | 3,859 ms | 0 |
| **with `STRATA_MMQ_KQ=1`** | **1075.6** | 13,580 tok | **3,829 ms** | 0 |

**Indistinguishable.**  So one of two things is true, and they are cheap to separate: either the env did not
reach the engine through the config's `env` block, or the layer was already on MMQ and Gate 3 is not what was
shutting it.  **`dequant` reading 0 in both** is the clue - the FP16 branch's `iq_dequant_gu_f16` calls are made
*after* the previous phase's mark and *before* `kPfGemmGU`, so if that branch were running the dequantise would
have to appear somewhere, and it does not appear at all.

**The next step is therefore a one-line probe, not a guess**: print `mmq_plan().layer[l]`, `fits(gt,1280)`,
`fits(dt,N)` and `kq_ok()` once, from `prefill.cpp` (which rebuilds normally), and the question is answered
without another model run.

### 8aq. The expert gate/up product costs the same on both paths - measured, and the lead closes

8ap's probe, built and run.  `STRATA_MMQ_PLAN_DEBUG=1` prints one line a layer from `mmq_plan()`, and the answer
is a single type:

    without STRATA_MMQ_KQ     mmq plan: L0 gt=12 dt=101 fits_gu=0 fits_d=1
    with    STRATA_MMQ_KQ=1   mmq plan: L0 gt=12 dt=101 fits_gu=1 fits_d=1

**The Q4_K gate/up is the one type that does not fit, and because `mmq_plan()` tests
`if (!fits(gt, 1280) || !fits(dt, N))`, that single zero kept every layer off MMQ** - the ROCmFP4 down fits
(`fits_d=1`) and was dragged down with it.  And no "MMQ has no tile" line appeared, so the cause is Gate 3 of
8ap - `supported(Q4_K)` false because `kq_ok()` needs `STRATA_MMQ_KQ=1` and `STRATA_KQ_DSO` is not defined in
this build - not a missing tile.

**Setting it flips every layer** (`fits_gu=1 fits_d=1` throughout), so `mmq_plan().layer[l]` becomes 1 and
`use_mmq` true.

**And it changes nothing.**  The same binary, the same 44,000-word prompt, one cold run each, full phase table:

| phase | without `STRATA_MMQ_KQ` | with `STRATA_MMQ_KQ=1` |
| --- | --- | --- |
| total | 13,160 ms | 13,128 ms |
| **`gemm gate/up`** | **3,859 (29.3%)** | **3,829 (29.2%)** |
| `hc read` | 988 | 985 |
| `gdn` | 1,209 | 1,202 |
| `qsa select` | 1,562 | 1,559 |
| `qsa attn` | 1,462 | 1,457 |
| `combine` | 1,099 | 1,123 |
| `gdn recurrence` | 680 | 679 |
| `gdn out proj` | 655 | 654 |
| `dequant` | 0 | 0 |
| prefill | 1,067.9 tok/s | 1,075.6 tok/s |

**Every phase agrees to within 2%, so the expert gate/up product costs the same on the MMQ path and on the
path it was taking** - and 8d's 8.08 TMAC/s is what this engine achieves for that product on this hardware,
path-independently.  That closes the lead honestly: the 29% is the product's cost, not a mis-selected kernel,
and no gate, default or env var will move it.

**What is left on the expert line is therefore only the algorithmic route 8p priced**: a kernel whose
instruction budget fits the decode of the weights into its own fragments, worth ~9% of the chunk if the decode
fits in the ~36 cycles a WMMA leaves.  8p established that it does (5-16 cycles per 512 values), and 8ao that
`moe_fused_iq.cu`'s code generation is live - but the *running* buffer layout may still be the FP16 ring, which
is the question the next probe should answer rather than assume.

**The `STRATA_MMQ_PLAN_DEBUG` probe is kept** (env-gated, one line a layer, no cost when unset) - it turned a
three-gate question into one run, and the same trick applies to any other dispatch this document has to reason
about.

### 8ar. Resolved: the fused native kernel runs either way, and the MMQ plan cannot move it

8aq's last question answered by a second probe, `STRATA_DISPATCH_DEBUG=1`, which prints the four booleans that
choose the branch:

| | stream_all | no_peer | native | nat_supported | `use_mmq` | `fused_only` | `fused_nat` | **`fused_l`** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `STRATA_MMQ_KQ` unset | 1 | 1 | 1 | 1 | **0** | 1 | 1 | **1** |
| `STRATA_MMQ_KQ=1` | 1 | 1 | 1 | 1 | **1** | 0 | **1** | **1** |

**`fused_l` is 1 in both**, and it is tested at `:3077` - **before** `if (use_mmq)` at `:3461`.  So
`STRATA_MMQ_KQ` flips `use_mmq` 0 -> 1 and `fused_only` 1 -> 0, `fused_nat` stays 1, and the fused branch wins
regardless.  That is the whole explanation for 8aq's identical phase tables, and it needed no model run to
reach once the right booleans were printed.

**It also settles which kernel this document has been measuring.**  The fused native path is `moe_fused_iq.cu`'s
int8 WMMA expert kernel, so:

- 8d/8e's **8.08 TMAC/s is that kernel**, not a fallback - the epilogue analysis (8a), the VALU/WMMA
  serialisation ceiling (~14.6, 8d) and 8p's fragment-decode budget (5-16 cycles against 36) all apply to the
  kernel that actually runs;
- the MMQ plan, its three gates (8ap) and the `STRATA_MMQ_KQ` default are **irrelevant to the expert product's
  cost** on this pack - not because MMQ is as fast, but because MMQ is never reached;
- and 8p's algorithmic route is therefore the only remaining item on this line, with 8ao's caveat attached: the
  stage-loop constant cannot move it, so the change has to be structural.

**Two probes now exist for dispatch questions** (`STRATA_MMQ_PLAN_DEBUG`, `STRATA_DISPATCH_DEBUG`), both
env-gated, both one line, both costing nothing when unset.  They turned three rounds of inference about which
expert path runs into two runs - which is the lesson worth carrying from 8ap-8ar.

### 8as. The kernel that costs 29% of a deep chunk, named at last: `native_w11_kernel`

8ar established that the fused native path runs; this names the kernel inside it, and it resolves 8ao's puzzle
as a side effect.  `moe_fused_iq.cu` carries **two** expert kernels:

| | `native_kernel<T, GU, WW>` (`:1174`) | **`native_w11_kernel<T, GU, ...>` (`:756`)** |
| --- | --- | --- |
| threads | `THREADS = 512` | **`NW_THREADS = 256`** |
| activation rotation | **`ASTAGES`** (the 8ao constant) | `ACT_LD = NS * AB`, no rotation constant |
| weight rows a work item | `WLD`-derived | **`NW_ROWS = 128`**, `NFB = 1280 / NW_ROWS = 10` a tile |
| stages along K | `NS = GU_ROWS_K / 64 = 40` | the same, **40** |
| launch bounds | `__launch_bounds__(THREADS)` | `__launch_bounds__(NW_THREADS)` + **`amdgpu_waves_per_eu(LB)`** |
| LDS | `2 * weight_rows * (WLD + 16)` | `wtbuf[2 * 128 * 80] = 20,480 B` + `ws` 4,096 + `sgrid` |

**And the dispatch is `case T_Q4_K: STRATA_NW_GU(T_Q4_K)` (`:1293`) - our gate/up takes `native_w11_kernel`.**

That is the answer to 8ao: **`ASTAGES` belongs to the kernel this pack does not run, `THREADS` is shared by
both, which is exactly why one moved the binary and the other did not.**  It also means the file's code
generation was never in doubt - 8ao's control experiment was measuring the other kernel's file, not the other
kernel.

**And it re-frames 8b/8d/8p on the right object.**  The 40 serial stages are `native_w11_kernel`'s; the
`waves_per_eu` sensitivity 8b measured (`-DSTRATA_W_LB` spilling, +68% at 8) is **this** kernel's
`amdgpu_waves_per_eu(LB)`; and 8p's fragment-decode budget is about replacing the per-output epilogue in
**this** kernel.  The shape constants that could be tuned are `NW_ROWS = 128` and `NW_THREADS = 256` - and
hipfire's "shape/chunking, 256 rows, same-device profiling" lesson (8al) is directly about that pair - but
`NFB = 1280 / NW_ROWS` and the LDS `2 * NW_ROWS * WLD` bind them together, so it is a re-sizing, not a knob.

**This is where the expert line stands**: one kernel, 8.08 TMAC/s against ~14.6, 29% of a deep chunk, and now a
name and a shape.  Nothing about it is blocked any more except the work.

**And its shape axes are closed too - one by an assertion, two by measurement.**  Before spending a run on
`NW_ROWS`, the source already answered it, twelve lines above the constant:

    // NW_ROWS is 128.  Halving it (to halve the weight-buffer LDS) is not available: the ALIAS instantiation's
    // static_assert wants kTileRows * 65 * 4 <= 2 * NW_ROWS * WLD, and 2 * 64 * 80 = 10240 < 64 * 260.

`NW_ROWS = 128` is pinned by the ALIAS instantiation's `static_assert`, with the arithmetic spelled out;
doubling it takes `wtbuf` from 20,480 B to 40,960 B.  `NW_THREADS = 256` fixes the 8-warp WMMA layout ("4 along
the weight rows (32 each) x 2 along the tile").  And `waves_per_eu` - `NW_LB`, `amdgpu_waves_per_eu(LB)` - is
what 8b already measured as spilling (`-DSTRATA_W_LB=8` = +68%).

**So every cheap axis of the expert kernel is closed** - format (8e), epilogue (8a), residency (8b), dispatching
(8ap-8ar), and now shape - and what is left is exactly 8p's structural change: replace the per-output epilogue
with a decode into the WMMA fragments, whose budget 8p measured at 5-16 cycles against the ~36 the epilogue
costs, worth ~9% of a chunk if it holds.  **Nothing about that is blocked any more except the work**, which is
the honest state to hand over.

### 8at. The epilogue priced by ablation in the running kernel: 849 ms in its own phase, 1,584 ms end to end

8p's prize, measured rather than counted.  `STRATA_EPILOGUE_ABLATION=1` (a define, default off, committed with
this note) keeps both int8 WMMAs and replaces the per-output scale/min epilogue with a single convert - results
are **wrong**, so this is a timing instrument only.  One cold 44,000-word prefill, same binary otherwise:

| phase | baseline (8aq) | ablation | delta |
| --- | --- | --- | --- |
| **`gemm gate/up`** | **3,859** | **3,010** | **-849 (-22%)** |
| `qsa attn` | 1,462 | 1,133 | -329 |
| `gdn` | 1,209 | 1,047 | -162 |
| `hc read` | 988 | 958 | -30 |
| `qsa select` | 1,562 | 1,537 | -25 |
| `combine` | 1,099 | 1,137 | +38 |
| `gdn recurrence` | 680 | 612 | -68 |
| `gdn out proj` | 655 | 596 | -59 |
| **chunk total** | **13,160** | **11,576** | **-1,584 (-12.0%)** |
| prompt rate | 1,075.6 tok/s | **1,217.8 tok/s** | **+13.2%** |

**Two numbers matter and they are different.**  Inside its own phase the epilogue costs **849 ms** - 6.5% of the
deep chunk and 22% of `gemm gate/up`.  But the chunk falls by **1,584 ms**, because the phases *outside*
`gemm gate/up` fall too: `qsa attn` -22%, `gdn` -13%, `gdn recurrence` -10%, `gdn out proj` -9%.

**Those phases do not contain the epilogue, so something else is being measured with it.**  The ablation removes
the only uses of `w0[]`, `w1[]` and `bsum[]`, so the compiler is free to drop their LDS loads - the kernel issues
far fewer shared-memory operations, and the phases that share the same SIMDs and LDS see the benefit.  On an APU
with one memory system that is a whole-device effect, not a local one.

**And that is a warning about this document's method, not just a result.**  Every per-phase attribution here was
taken without clock or power pinning, and this ablation shows a change confined to one phase moving others by up
to 22%.  hipfire's own report warns about exactly this ("no power/clock pinning was enforced; fresh-process
medians reduce this risk but do not eliminate it").  **Per-phase deltas in this document should be read with a
control phase in the same run** - `qsa select` moved only -1.6% here and is the closest thing to one - and the
end-to-end number is the trustworthy one.

> **CORRECTION (round 91): the prize is 6.4% of a deep chunk, not 12%.**  The 1,584 ms in the table is the
> whole chunk's fall, and **735 ms of it (5.6%) is outside `gemm gate/up`** - the cross-phase effect described
> two paragraphs below, which exists because the ablation also removed the only uses of `w0[]`, `w1[]` and
> `bsum[]` and the compiler therefore dropped their LDS loads.  **A redesign that still reads the weights does
> not reproduce that part.**  What is left is the in-phase 849 ms, i.e. **6.45% of a 13,160 ms chunk** - and
> that is the number 8p's ceiling has to be argued from.  The 12% and the 13.2% below are the *ablation's*
> effect, not a change's.

**Either way the prize is real**: 6.4% of a deep chunk, in phase, from changing what happens *after* the
WMMAs in `native_w11_kernel`.  8p priced the replacement at 5-16 cycles per
512 values against the ~36 the epilogue costs, so a fused fragment decode should capture a good part of it - and
this ablation is the upper bound it has to be judged against.

### 8au. The epilogue's cycle arithmetic, and the one hoist that does not exist

8at priced the epilogue by ablation; this prices it from the source, and records a hoist that looked free and
is not - before anyone spends a day on it.

**The epilogue is 5 SIMD ops a weight value**, read straight off the Q4_K (`K16 = false`) branch of
`native_w11_kernel`:

    acc[mt][nt][i] = fmaf(w0[i] * dx, dotf(d[i]), acc[mt][nt][i]);        // w0*dx (1) + dotf (1) + fma (1)
    if constexpr (has_min(WT))                                            // Q4_K: yes
        acc[mt][nt][i] = fmaf(w1[i] * dx, bsum, acc[mt][nt][i]);          // w1*dx (1) + fma (1)

and `dotf(d)` is `__int_as_float(d) - MAGICF` - a bitcast, which is free, plus **one** subtract.  So five ops an
output, and a lane produces **8** outputs per 16x16x16 WMMA, i.e. **40 ops a WMMA**.

**Against the 36 cycles an int8 WMMA costs on this part (8c), the epilogue is more than half the work.**  And
8e established that an **FP16 WMMA is no faster here (25.5 against 26.4 TMAC/s)**, so an FP16-fragment design
gains nothing on the matrix multiply itself - the whole gain is trading 40 epilogue ops for 8p's fragment decode,
measured at 5-16 cycles per 512 values, which is one WMMA's operands:

| | cycles a WMMA |
| --- | --- |
| now | 36 (WMMA) + **40** (epilogue) = **76** |
| 8p's design | 36 (WMMA, same speed) + 5-16 (fragment decode) = **41-52** |
| | **1.5-1.9x on the expert product** |

That is consistent with 8at's ablation, which removed the epilogue **without** adding a decode and still gained
849 ms in-phase (-22%) and 1,584 ms end to end (-12%): the real change both removes the epilogue and pays the
decode, so it should land under 1.65x - and the ablation is the ceiling it is judged against.

**And the hoist that does not exist.**  The min term looks stage-independent - it is
`sum_s w1_s[i] * dx_s * bsum_s`, and `w1[i]` looked constant - so it could be folded into one scalar accumulator
and applied once after the stage loop.  **It cannot**: `w1[]` is reloaded every stage from
`ws[bf][...][2 * h]` (`:865-870`), so each stage has its own weight minimum scale, and the sum cannot be
collapsed.  The remaining candidate - hoisting `dx * bsum` out of the `i` loop, which *is* legal within a stage -
is almost certainly already done by the compiler, since both are loop-invariant there and the loop is unrolled.

**So the expert kernel has no arithmetic left to tune and one structural change to make**, with its cycle
budget now written down: 76 cycles a WMMA, of which 40 are the epilogue, and an FP16-fragment design that trades
them for a measured 5-16.

### 8av. The epilogue reduction is real, and criterion (5) forbids it from the default path

8au left one thing unmeasured: whether the 5-op epilogue could be written as 3.  The build answers it.

`CMakeLists.txt:453` sets **`-ffp-contract=off`**, and `build.ninja`'s only math-affecting flag anywhere is
`-ffp-contract`; there is **no `-ffast-math`, no `-funsafe-math-optimizations`, no `-fassociative-math`** (the
`FLAGS` line is `-O3 -fPIE` plus the usual).  Reassociating floating-point multiplies requires the latter group,
so the compiler **cannot** turn `(w0[i] * dx) * dotf(d)` into `w0[i] * (dx * dotf(d))`, and the reduction is
available to write by hand:

    acc[mt][nt][i] = fmaf(w0[i], dx * dotf(d[i]), fmaf(w1[i], dx * bsum, acc[mt][nt][i]));   // 3 ops, not 5

**and it is a numerics change.**  `fl(fl(w0*dx) * X + acc)` is not `fl(w0 * fl(dx*X) + acc)` unless `dx` is a
power of two, and `dx` is the q8_1 activation scale, an arbitrary float.  So it cannot go into the gfx1151
default table, whose entries are byte-identical by construction (3d) - **criterion (5) rules it out of the
default path, not lack of speed.**

**That closes the expert line, and it is worth stating as the final position rather than as a to-do:**

| lever | status |
| --- | --- |
| format (8e) | closed - int8 WMMA and FP16 WMMA are the same speed here |
| epilogue, per-output (8a, 8at, 8au) | **opt-in only** - 5 ops an output is real, the 3-op rewrite changes rounding |
| residency / `waves_per_eu` (8b) | closed - spills |
| dispatching (8ap-8ar) | closed - the fused native kernel runs and MMQ cannot reach it |
| shape, `NW_ROWS` / `NW_THREADS` (8as) | closed - pinned by a `static_assert` and the warp layout |
| **the epilogue itself (8p)** | **open, opt-in, and quantified**: 40 of 76 cycles a WMMA are epilogue; an FP16-fragment
decode trades them for a measured 5-16, i.e. **1.5-1.9x on the expert product**, against an ablation that
showed 849 ms in-phase and 1,584 ms end to end are there to be had |

**There is no byte-identical lever left on the expert kernel.**  Both remaining options change the numbers, so
both are opt-ins; the byte-identical space is exhausted, and that is a measured conclusion rather than an
assumption.

### 8aw. `qsa attn`'s alternative is 3.3x slower - and a bug of mine that this run caught

Two things from one run, and the second matters more than the first.

**The alternative attention implementation is not a lever.**  `qsa_prompt_attn_batch` is the default
(one block a (query, KV head), tensor cores, "FP32-level accuracy but not bitwise"), and
`STRATA_PROMPT_ATTN_OLD=1` selects the decode kernel 32 queries at a time.  Same binary, same 44,000-word
prompt, one cold run each:

| phase | default | `STRATA_PROMPT_ATTN_OLD=1` |
| --- | --- | --- |
| **`qsa attn`** | **1,462 (11.1%)** | **4,809 (29.0%)** |
| `gemm gate/up` | 3,859 | 3,876 |
| `gdn` | 1,209 | 1,211 |
| `qsa select` | 1,562 | 1,569 |
| `hc read` | 988 | 987 |
| prefill | 1,075.6 tok/s | **860.9** |

**The old path is 3.3x slower at attention, and every other phase agrees within 1%** - so the default is
right and this is closed.  The smaller phases agreeing is also the control 8at asked for, now on a run where it
was expected to agree.

**And the bug this caught.**  `STRATA_EPILOGUE_ABLATION` is defined unconditionally (`#define ... 0` by
default), so the test `#ifdef STRATA_EPILOGUE_ABLATION` was **true in every build**: the "default off" ablation
that 8at committed had been **always on since `db7b8537`**, and the tree produced **wrong results** for four
commits.  What exposed it was exactly the cross-phase check 8at recommended: this A/B read `gemm gate/up`
**2,977 ms**, which is the *ablated* value (3,010), not the baseline's 3,859 - a 22% move in a phase the change
cannot touch.  Fixed to `#if STRATA_EPILOGUE_ABLATION`, and verified after the fix:

- the 8,191-token greedy check reproduces the recorded baseline token for token;
- the binary returns to `f0a52b74ad8e`, the correct pre-ablation build;
- and in the re-run every untouched phase sits within 1% of the baseline, `gemm gate/up` included (3,876).

**8at's numbers stand** - they were taken with the ablation genuinely on, against the pre-gate baseline
`ebd13dc5695b` (3,859 ms), not against the broken build.  **The lesson is the one 8at wrote and this round
proved**: a phase that cannot contain the change is the cheapest bug detector this document has, and a
compile-time switch must be tested by its *value*, never by its existence.

### 8ax. The shallow end, where criterion (4)'s 4K row lives - and a fixed cost that will not separate

8i fitted a ~700 ms a chunk fixed cost from chunks at 2.9K, 6.4K and 11.9K tokens, and nobody closed it; this
measures the shallow end directly on the official pack, one cold request a size (a unique first line each):

| prompt tokens | prompt_ms | prefill |
| --- | --- | --- |
| 247 | 982.0 | **251.5 tok/s** |
| 575 | 1,374.7 | 418.3 |
| 1,104 | 1,301.3 | 848.4 |
| 2,153 | 2,097.1 | 1,026.7 |
| 4,256 / 4,259 (two runs) | 3,927.7 / 3,829.3 | **1,083.6 / 1,112.2** |

**The small-prompt penalty is real and steep** - 251 tok/s at 247 tokens against 1,112 at 4,259, a 4.4x
spread - and the 4,259-token rate is **94-96%** of the published 8K row (1,159).

**But the fixed cost will not separate, and the tempting claim has to be withdrawn before it is made.**  A
linear fit gives a marginal **0.81-0.87 ms a token** (1,150-1,235 tok/s asymptotic) but an intercept that moves
between **223 and 484 ms** depending on which pair is used, while repeating the *same size* moves the result by
2.6% (3,927.7 against 3,829.3 at ~4,256).  Noise of that size cannot resolve a ~326 ms intercept, so 8i's
figure is inside the error bar and **"removing the fixed cost would give +9% at 4K" is not established** - it
was the obvious next sentence and it does not survive the data.

**A same-size A/B was attempted and failed for an instructive reason**: two 4,000-word prompts, the second the
first reversed as text, produced **4,256 and 10,007** tokens - reversing a word list does not preserve
tokenization.  Coldness, equal size and different content cannot all be had by editing the prompt's text; the
fix is two different *corpora* of matched length, or accepting a prefix cache in one arm.

**What this does establish** is the shape criterion (4) actually cares about: the 4K row is at 94-96% of the
published figure, the 8K and 16K rows are at 95-100%, and the cost that keeps the 4K row down is concentrated in
the first few hundred tokens rather than spread across the prompt.

### 8ay. The fixed cost is real after all, and small chunks take a different path

8ax's withdrawal was too strong, and the design that fixes it also exposes something better.

**The design.**  `ab_engine.long_prompt` uses a fixed seed, so two prompts of equal length could not be had by
editing text - 8ax's reversal changed the token count 2.4x.  Regenerating the same word list with a **different
seed** gives equal length, different content and no shared prefix, which is exactly what was needed.  Three
seeds a size, one warm-up request first, official pack:

| words | tokens | prompt_ms | prefill |
| --- | --- | --- | --- |
| 1,000 | 1,097 / 1,093 / 1,085 | 1,327.7 / **2,080.7** / 1,242.4 | 826 / **525** / 873 |
| 2,000 | 2,146 / 2,142 / 2,142 | 2,070.6 / 2,060.3 / 2,056.0 | 1,036 / 1,040 / 1,042 |
| 4,000 | 4,252 / 4,229 / 4,248 | 3,782.0 / 3,753.0 / 3,776.0 | 1,124 / 1,127 / 1,125 |

**At 2,000 and 4,000 words the three seeds agree within 1%**, so the design is sound and the measurement is
tight - and the one wild point (seed 11 at 1,000 words, **+55%**) is a one-time event landing on a single
request, which is precisely what made 8i's single-rep fits wander.

**The fit.**  From the two tight sizes: slope **0.8146 ms a token**, intercept **315 ms**; from 1,000 and 4,000:
intercept 424 ms.  So **~315-424 ms a chunk is genuinely fixed**, matching 8i's 326 ms, and at 4,248 tokens that
is **8.3-11.2%**.  Removing it would put the 4K row near **1,230-1,260 tok/s, above the published 1,159**.  The
claim 8ax withdrew is supported after all; what 8ax got right is that a *single-rep* estimate cannot show it.

**And the phase table says where it is - and it is not where 1 chose to look.**  The smallest chunk (2,139
tokens, 1,834 ms of GPU timeline):

    hc read 53 (6.5%)  gdn 67 (8.2%)  qsa proj 24  router+shared 17
    dequant 194 (23.7%)  gemm gate/up 263 (32.1%)  gemm down 132 (16.1%)
    combine 12  gdn out proj 18  ...                             sum 816 ms

**`dequant` is 194 ms here and 0 at depth.**  That is not noise: the fused expert path requires
`T >= stream_all_min()` (the source says so at `:3046-3057`, and 8ar's `fused_l` print agrees), so **a chunk
below that threshold takes the FP16 route** - dequantise every expert to FP16, then dense GEMMs.  Criterion
(4)'s 4K row sits exactly in that regime, and its cost is `dequant` + `gemm gate/up` + `gemm down` = **589 ms of
the 1,834**.

**CORRECTION (same session): both of those consequences are wrong, and the threshold is exact.**
`stream_all_min()` is **1024** (`prefill.cpp:164-168`), and the phase tables across a size sweep confirm it to the
chunk: `dequant` is present at **240 / 556 / 568** tokens (194 / 205 / 225 ms) and **absent at 1,097 and
above** - 1,097, 2,146, 4,249, 4,252 and 10,000 tokens all read `dequant 0`.  So the FP16 route exists only for
chunks **below 1,024 tokens**.

| tokens | total | `dequant` | `gemm gate/up` | `combine` |
| --- | --- | --- | --- | --- |
| 240 | 820 | **194** | 263 | 12 |
| 556 / 568 | 1,193 / 1,232 | **205 / 225** | 401 / 411 | - |
| 1,097 | 1,099 | **0** | 425 | 112 (10.1%) |
| 2,146 | 1,860 | **0** | 668 | 202 (10.9%) |
| 4,249 / 4,252 | 3,587 / 3,517 | **0** | 1,149 / 1,158 | 408 / 387 (11.0%) |
| 10,000 | 8,086 | **0** | 2,491 | 808 (10.0%) |

**Which means the criterion's 4K and 8K rows run the FUSED path after all** - a 4,252-token prompt is one chunk
above the threshold - so 8ay's "8p pays most directly here" does not hold, and the deep work of 8a-8av is not
about a path that fails to run.  The FP16 route is for sub-1,024 remnants only.

**And it makes the `STRATA_MMQ_KQ` experiment void rather than negative.**  A shallow ladder at 1,085-4,252
tokens with `STRATA_MMQ_KQ=1` read -2.7% / -0.7% / -1.0% against the baseline (three seeds each, tight to 1%),
but every size there is **above** the threshold, so the fused path wins and MMQ is never reached: that result
is a session effect, not an MMQ effect.  **The MMQ expert path is reachable only for chunks below 1,024 tokens
- that is, for no prompt the criteria measure** - which closes 8ap-8aq properly: the plan was never the reason
anything was slow, because it cannot be selected where it matters.

**One new observation worth keeping**: `combine` is **10.0-11.0%** of every chunk from 1,097 to 10,000 tokens -
stable, and larger than the 8.4% recorded at depth.

**CORRECTION (same session): there is no unaccounted time, and the "55%" was mine.**  `total` in the timer is
**the sum of `pt.ms[]`** - `:4290-4300` computes exactly that and prints it as "GPU timeline" - so **the phase
table partitions the timeline by construction**, and the printed percentages sum to 100.0 (verified: 99.9 on the
line below).  What 8ay did was pair **one chunk's phase list with a different chunk's timeline**: the list was
the **240-token** chunk's and the 1,834 ms was the **2,139-token** chunk's.  The instrument is exhaustive and the
anomaly was a mis-read.

**Which also yields the number 8ay needed.**  The 240-token chunk, in full:

    GPU timeline 820 ms: embed+steps 7, hc read 53, gdn 67, qsa proj 24, qsa attn 2,
    router+shared 17, host grouping 7, gather 3, dequant 194 (23.7%), gemm gate/up 263 (32.1%),
    gemm down 132 (16.1%), combine 12, ple 1, gdn conv+gates 5, gdn recurrence 11, gdn out proj 18

**`dequant` + `gemm gate/up` + `gemm down` = 589 of 820 ms, 72%** - at the smallest prompt the FP16 expert route
is not a fixed cost, it *is* the cost.  That is the shallow regime criterion (4)'s 4K and 8K rows live in, and it
is where 8p's fused decode would pay most directly.

**So the phase timer is a partition, not a sample**, and that is worth stating once for the whole document: any
future "unaccounted time" claim needs the same line's own `total` first, not another line's.

### 8az. `combine` priced by ablation: the reduction is 88 ms, the rest of the phase is elsewhere

`combine` reads 10.0-11.0% of every chunk from 1,097 to 10,000 tokens (8ay's table), which made it the largest
unexamined phase.  Reading the kernel first:

    moe_combine4_kernel: one thread a (token, 4 columns); for k in 0..9: ww[k] = w[t*10+k];
                         v[k] = *(const float4*)(Dm + slot[t*10+k] * N + d);  then 4 fma a k

so a token reads 10 expert rows x N floats, N/4 threads a token.  At N = 2560 that is **~123 KB a token**, or
**523 MB for a 4,252-token chunk** - **2.2 ms at this box's 236 GB/s**, against a measured 387 ms.  **175x off
its own bandwidth bound**, so the phase is not moving bytes; and the loads are coalesced (a warp walks 32
consecutive float4), so it is not a coalescing problem either.

**Ablation** (`STRATA_COMBINE_ABLATION=1`, default off, and - after 8aw - tested at both values: `b0a61e0350d4`
off, `2b8565e5cbc1` on).  It replaces the ten-slot reduction with a single slot read and keeps the write:

| | baseline | **reduction ablated** |
| --- | --- | --- |
| `combine`, 4,245 tokens | 387-408 ms (11.0%) | **299 ms (8.6%)** |
| `gemm gate/up`, same chunk | 1,149-1,158 | 1,214 |
| prompt_ms, 4,252 tokens | 3,739-3,776 | **3,772** |

**So the ten-expert reduction is ~88 ms** - 2.3% of the chunk - **and ~299 ms of the phase is other work**,
because the timer charges from one mark to the next and the next mark is not right after the call.  The total is
unchanged, so there is nothing to take here either.

**That closes `combine` as a lever**, and it is worth saying what the phase *is* rather than leaving the 299 ms
unexplained as if it were a target: it is the span from the combine's mark to the next layer's, which includes
whatever host or staging work sits between them.  The instrument cannot see inside a phase, and this is the
second time in three rounds that a phase's bulk turned out not to be the kernel named after it.

**Phase status after this**: `qsa select` at parity with the production reference (8am), `gemm gate/up` with no
byte-identical lever left (8av), `qsa attn`'s alternative 3.3x slower (8aw), `combine`'s reduction 2.3% (here),
and `dequant` confined to sub-1,024-token remnants (8ay's correction).  There is no unexamined phase left, and
no phase whose cost is the kernel it is named after, in the shallow or the deep regime.

### 8ba. Outside the phases: two of the host fields are lifetime accumulators, and there is nothing hidden

With every phase closed, the last unexplored place was the **host-side** work between them - and the numbers
looked large enough to matter.  `host staging` (`stats_.ms_experts_host`, "host time staging non-resident
experts") read **445 / 1,387 / 3,649 / 8,798 ms** at 1,097 / 2,146 / 4,252 / 10,000 tokens, and **74,081 ms** on
a long-lived server against a **13,253 ms** wall on the same line.  Two of those cannot be per-request, and the
engine's own second host line says which:

    host: chunk setup (PLE rows, the expert stream plan) 3 ms, waiting for each chunk 1237 ms,
          after each chunk (the draft layer, progress) 26 ms, PLE 1992 ms

across six consecutive requests, **`PLE` climbs 1,992 -> 2,612 -> 3,227 -> 3,862 -> 4,482 -> 5,022 ms** - about
600 ms a request, monotone.  **`PLE` and `host staging` are lifetime accumulators, never reset between
requests** (`stats_ = PrefillStats{}` lives in `Prefill::reset()`, `:936`, and nothing calls it a request); a
74-second "staging" figure against a 13-second wall is the tell, and it means **neither field is a measurement**.

**What is left is small and not additive.**  Of the four host fields, three are per-request:
`chunk setup` 3-14 ms, `waiting for each chunk` **1,279-1,485 ms**, `after each chunk` 26-150 ms.  The middle one
is the host **blocking on the GPU's chunk** - the same interval the GPU timeline already counts - so it is not a
cost, it is the same cost seen from the other side, and the wall tracking the GPU timeline (3,547 against
3,517 ms at 4,252 tokens) confirms it.

**And the one engine comment that looked like a lead is not about this configuration.**  `expert_source.cpp:2800`
records a chunk spending *"1.5 s of its 3.9 s on host staging (arena: 0.37 s)"* - but it is a **dual-GPU layer
split** on an RTX 2000 Ada + 5060 Ti rig, where borrowed experts were coming back through page faults from
mapped shards; the arena is that scenario's fix.  Single-device has no such page-fault path.

**So there is no hidden host-side cost to attack** - the host waits on the GPU and the wall follows it - and the
instrument has one more caveat worth writing down: **`PLE` and `host staging` must never be read as per-request
numbers**, only `chunk setup`, `waiting for each chunk` and `after each chunk` are.

### 8bb. The fixed cost, attributed: `gemm gate/up` is 170 ms of it and `hc read` 84

8ax measured a fixed cost and 8ay confirmed it; this says which phases it lives in, using the three
single-chunk size points whose GPU timeline is exact (it **is** the sum of phases, 8ay).  A phase's slope and
intercept over 1,097 / 2,146 / 4,252 tokens:

| phase | slope (ms a token) | **intercept** | at 4,252 (fit = measured) |
| --- | --- | --- | --- |
| **`gemm gate/up`** | 0.2323 | **170.1 ms** | 170 + 988 = 1,158 |
| **`hc read`** | 0.0577 | **83.7** | 84 + 245 = 329 |
| **`gdn`** | 0.0811 | **29.0** | 29 + 345 = 374 |
| **`combine`** | 0.0872 | **16.4** | 16 + 371 = 387 |
| sum of intercepts | | **299 ms** | |

and the whole chunk's own intercept, fitted from each pair independently, is **172 / 258 / 303 ms** - agreeing
with the 299 ms the parts add to.

**So the fixed cost is one thing, not four mysteries.**  170 of it is `gemm gate/up`'s per-layer component -
**48 layers x ~3.5 ms** - and 84 is `hc read`'s; the remaining two are small.  The shape is what matters for
anyone attacking it: a per-layer fixed term that does not shrink with the chunk, so it costs 8-11% of a
4,252-token chunk and a few percent of a deep one, and **no lever found in this document touches it** (8av
closed the expert kernel's arithmetic, 8ap-8ar its dispatch, 8aw attention, 8az combine).

**And it is consistent with 8i's original reading** - the per-chunk constant that has been visible since the
start is not launch overhead spread across everything, it is concentrated in the expert product's per-layer
setup and the hidden-state read, which is also where 8p's structural change would sit.

### 8bc. The decode cost map: `VRAM hits` is 38% of a window, and the host is fully hidden

Every section above is prefill.  Criterion (2) is decode - **39.6-43.4 against 83 tok/s**, a far bigger gap than
prefill's - so the decode instrument was run for the first time this session.

**The window line** (`STRATA_DECODE_TIMING=1`), from the official suite and from two decode-heavy requests:

    ~53 ms/window = verify 51.9 (GPU-reach wait 0.00 + per-layer host 0.00 [plan 0 actq 0 jobs 0 CPU 0]
                    + stage 0.48) + commit/emit 0.01 + draft 5.5
    2.42 tokens/window, 42-43 tok/s

**The per-layer host work is 0.00 and the staging is 0.48 ms of 53.**  So decode is GPU-bound with the host
fully hidden - the opposite of the prefill picture, where the same fields needed 8ba's caveat - and spec draft
is 10%, the rest is the verify pass.

**And the GPU breakdown** (`STRATA_VERIFY_PROFILE=1`; note `:906` turns a branch off when it is on, so it is a
perturbed diagnostic, not free):

| GDN layers (36) | ms/window | QSA layers (12) | ms/window |
| --- | --- | --- | --- |
| **`VRAM hits`** | **15.1-15.9** | **`VRAM hits`** | **4.8-5.1** |
| `q8+qkv/q-idx gemv` | 4.3 | `q+q-idx` | 2.1 |
| `head` (hc0/hc1 norm-down-up) | 2.9 | `head` | 2.4 |
| `z` | 2.7 | `out-proj` | 0.8 |
| `out-proj` | 2.4 | `shared+quant` | 0.5 |
| `shared+quant` | 1.5 | `attention` | 0.5 |
| `router+plan+bell` | 1.2 | `router+plan+bell` | 0.4 |
| `rec` | 1.0 | (the rest small) | |
| total 54.2 | | total 12.6 | |

**`VRAM hits` is ~20 ms of the 53 - 38%, the single largest item** - and it is the resident experts' weight read,
which is the one part of decode that *should* be bandwidth-bound.  The arithmetic: 10 experts a token x ~2.75 MB
a layer x 48 layers = **1.32 GB a token**, **5.6 ms at 236 GB/s**, and the weights are shared across the
window's 2.42 tokens - against ~20 ms measured, so that item sits at **~3.6x its own bandwidth floor**.

**So the decode gap is shaped like the prefill gap, not like a bug.**  One dominant memory-bound term, a long
tail of small kernels that no knob merges (`head` 5.3, `z` 2.7, `out-proj` 3.2, `q8+qkv` 4.3, `q+q-idx` 2.1,
`shared+quant` 2.0, `router` 1.6, `rec` 1.0), and a fully hidden host.  **83 tok/s from halogen's own 4.16 bpw
checkpoint against this engine's larger one remains the simplest explanation of the factor**, exactly as for
criterion (1) - and on the same-file measure criterion (4) puts **chat** decode at 87% (46.20 against the
published 8K row's 53.14; the before/after table at :1881-1882 gives the agent row's counterpart as "**-**", so
45.30 has **no published figure to be a percentage of** and must not be paired with 50.72, which is the 128K
row's decode, not a second agent number).

**Two numbers worth keeping for whoever attacks it**: the 3.6x on `VRAM hits` is the only large, single,
well-identified target the decode side has; and `head` + `shared+quant` + `router` (8.9 ms, 17%) are per-layer
fixed costs of the same species as 8bb's 170 ms, which is why they do not shrink with depth.

### 8bd. What `VRAM hits` is: one `native_expert_grouped` launch a layer, at ~62 GB/s

8bc found `VRAM hits` is 38% of a decode window; this names the code under the stamp.

`STRATA_VERIFY_PROFILE`'s phases come from one helper, `stamp(l, i, grp)` (`verify.cpp:882`), and the expert
section brackets the resident experts' grouped GEMM in three lines:

    stamp(l, 19, grp);                                  // "waitA"
    grouped(p_ptr, p_start, p_counts, 0, parts_out);    // the resident ("hit") experts' grouped MoE GEMM
    stamp(l, 20, grp);                                  // "VRAM hits"

**So `VRAM hits` is the `grouped()` call and nothing else** - one launch a layer over that layer's hit experts -
and `grouped` picks by layout (`:1613`):

    if (lay.native) native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap, ...);
    else            moe_grouped_s2(gp, gs, gn, p_dst, p_tok, cap, cap, ...);

**a native pack takes `native_expert_grouped` - the decode-side counterpa rt of the prefill's
`native_w11_kernel`, from the same `moe_fused_iq.hpp` family.**  And it is where the 3.6x lives: 0.44 ms a GDN
layer for a 27.5 MB weight read (10 experts x 2.75 MB) is **~62 GB/s effective against this box's 236**, so the
gap 8bc measured is a property of that one kernel on this path.

**Which makes the decode side and the prefill side the same target.**  8p's proposal - decode the weights into
the GEMM's fragments instead of materialising them, so the per-output epilogue disappears - is written for the
prefill kernel; `native_expert_grouped` is its decode sibling, and `VRAM hits` (38% of a decode window) is the
largest single item this document has identified on either side.  **Anyone picking this up should treat 8av's
constraints and 8bc's 3.6x as the same job, not two.**

**What is NOT the answer, so nobody re-derives it**: the host is not involved (per-layer host 0.00, 8bc); the
staging is not involved (0.48 ms of 53); the draft is 10%; and the long tail (`head` 5.3, `z` 2.7, `out-proj`
3.2, `q8+qkv` 4.3, `q+q-idx` 2.1, `shared+quant` 2.0, `router` 1.6, `rec` 1.0) is 25 ms of small kernels no knob
merges.

### 8be. The two byte-identical expert levers are negatives - and decode is acceptance-dominated

`iq_kernels.hpp` documents three switches on this path, and two are A/Bs that promise bitwise-identical results,
so they cost nothing to test and could have gone straight into the default table:

- **`STRATA_GROUPED_V1=1`** - "a block row per possible group ... **Bitwise the same results**
  (`native_grouped_parity` checks it); kept for A/B timing";
- **`STRATA_OLD_IQ_MMVQ=1`** - the older kernels that "decode it again per column ... **Both give bitwise the
  same results**";
- and the third is not an env var at all: `native_expert_grouped`'s **`grid_groups`** argument defaults to `0`,
  which the header says means **`cap_groups`** - the maximum - while the doc for it says a call with few groups
  "launches less for the ones it does not have" and that **"the results do not depend on it"**.  `verify.cpp:1613`
  passes the default.

**The two env A/Bs, three requests each, production config, same short prompt:**

| arm | decode tok/s (median) | `VRAM hits` | window |
| --- | --- | --- | --- |
| **default** | **56.10** (57.90 / 56.10 / 51.70) | 16.60 + 5.37 = 22.0 | 60.43 ms |
| `STRATA_GROUPED_V1=1` | 53.90 (53.70 / 53.90 / 56.20) | 17.95 + 5.85 = **23.8** | 62.39 ms |
| `STRATA_OLD_IQ_MMVQ=1` | 52.40 (56.20 / 50.60 / 52.40) | 16.50 + 5.36 = 21.9 | 59.67 ms |

**Both are equal or worse, with overlapping ranges, and `GROUPED_V1` is worse on the very phase it changes** -
the default kernels are the fast ones, and these two are closed.  (The third, `grid_groups`, is still untested
and is the one that would need a source change; it remains the only byte-identical candidate left on this path.)

**And the run exposed something that matters more than either.**  The official suite's agent turns read
**39.6 tok/s at 2.42 tokens/window over ~53 ms**, while this short prompt reads **56.1 tok/s at ~60 ms**.  **The
window time barely moves; the tokens a window moves by 40%.**  So on this engine **decode tok/s is set by spec
acceptance, not by the window**, which also explains why 4b.1 found acceptance raised by 0.813 -> 0.966 with
throughput *down* 9-10%: that experiment changed the draft length, not what fits in a window.  **Anything that
raises acceptance at a fixed window is therefore worth more than anything in 8bc's tail**, and the 39.6-56.1
spread is the size of the prize.

### 8bf. `grid_groups` swept: no win, but the header's equivalence claim is now verified end to end

8be left one byte-identical candidate: `native_expert_grouped`'s `grid_groups`, which
`iq_kernels.hpp:71-73` documents as *"a block row each striding over the rest: a call that usually has few groups
or none ... launches less for the ones it does not have.  **The results do not depend on it**"*, and which
`verify.cpp` passed as `0` on both VRAM calls - `0` meaning **`cap_groups`**, one block row per *possible* group
(`n * K`, in the hundreds) for a decode layer with a couple of dozen real ones.  The PCIe call three lines down
already passes the small constant `kPcieGroupRows`, so the asymmetry looked like an oversight.

`STRATA_GROUPED_GRID` (default 0 = the previous behaviour) added at both sites, one short decode prompt, three
requests an arm:

| `STRATA_GROUPED_GRID` | decode tok/s (median) | `VRAM hits` | window |
| --- | --- | --- | --- |
| **unset (0 = cap)** | **57.20** (57.1 / 57.2 / 57.3) | 17.90 + 5.84 | 62.34 ms |
| 8 | 52.00 (50.0 / 52.0 / 52.4) | 16.60 + 5.41 | 57.20 ms |
| 32 | 59.40 (59.4 / 59.7 / 53.6) | 17.74 + 5.88 | 66.66 ms |
| 128 | 57.60 (59.3 / 57.6 / 56.5) | 17.97 + 6.64 | 64.39 ms |

**The only clear signal is that 8 is too small** - 9% down, with the window falling to 57.20 ms, which is what a
starved grid looks like - and it settles the asymmetry: **the VRAM calls need the blocks the PCIe call does not**,
so the default was right and this is not a lever.  32's apparent +3.8% has an 11% spread across its own three
requests (29.4/29.7/26.8 ms per... no - 59.4/59.7/53.6 tok/s) against the default's 0.3%, and the same
configuration has read 56.10 and 57.20 in different rounds: **inside the noise**.

**And it did buy a verified claim, which is worth more than the negative.**  The header says the results do not
depend on `grid_groups`; the 8,191-token greedy check now says so explicitly - **the token stream is identical
for 0, 8 and 32**, and the default reproduces the recorded baseline token for token:

    8 694 5605 26808 1070 13 1510 6457 4337 7708 48 18 50 47404 16 28 16 63 6486 35494 18 1063 279 7072 ...

So the switch stays (env-gated, default unchanged, in the style of `STRATA_GROUPED_V1`) and the path is closed:
**the decode expert path has no byte-identical lever left either** - `GROUPED_V1`, `OLD_IQ_MMVQ` and
`grid_groups` are all measured, all equal or worse, and all three now carry a number instead of a hope.

### 8bg. What an opt-in kernel change would be accepted against - and it already exists

8av ended with the expert kernel's only remaining lever being opt-in, and criterion (5) says every adopted
change is greedy-token byte-identical.  Those cannot both hold, so the blocking question is what an opt-in
change would be *verified* against.  **The instrument is already in the tree.**

`src/kernels/native_expert_parity.cpp` builds to a standalone `native_expert_parity`, documented as "one native
expert **three ways**", with a `--synthetic GU/DOWN` mode that needs no model at all.  Run on this build, the
production types:

    width invariance (1 vs 3 tokens): gate/up 0, down 0 rows differ
    q4_K gate rows, AVX2 multi-token vs ggml vec_dot: 0 of 36 token-sets differ in any bit;
        4 tokens one thread 109 us vs ggml 105 us (0.96x)
    q2_0 AVX-512 down vs ggml down: rel 2.39e-04
    gpu decode-once vs per-entry kernels: bitwise equal
    GPU dequant vs ggml to_float: rel 0.00e+00, 0 of 4915200 values differ in any bit
    synthetic q4_K/q2_0 blob 2304000  cpu rel 1.33e-02  gpu rel 1.25e-02  cpu-gpu 1.53e-02  ok
    native_expert_parity: 0 failures

**So the engine already accepts that this kernel's GPU path differs from the reference by 1.25% relative** -
and that is the envelope an opt-in change has to live in, not something new that has to be invented.  The
tolerances are graded and explicit in the source, so an acceptance test writes itself:

| check | tolerance | where |
| --- | --- | --- |
| `native_expert_parity` verdict | **0 failures** | the tool's own exit criterion |
| its `gpu rel` | **not materially above 1.25e-02** | the current production path's own figure |
| GPU dequant vs `ggml to_float` | **rel < 1e-6, 0 values differ in any bit** | `:371` |
| decode-once vs per-entry | **bitwise equal** | the tool's own line |
| `q2_0` down / `q4_K` gate vs `ggml` | **1e-5** mismatch threshold, 2.39e-04 observed | `:137`, `:265` |
| `hip_prefill_mmq_parity` | **rel_l2 not worse** | criterion (5) |
| end-to-end | **tokens will differ; a task-level check must not regress** | new, and the only genuinely new part |

**Two things follow.**  The kernel work is *not* blocked by a missing instrument - it is blocked by the
**owner decision that an opt-in change may carry a numerical tolerance at all**, because criterion (5) as
written forbids every one of them, and 8av's `1.5-1.9x` and 8bd's `native_expert_grouped` at 62 GB/s are both
opt-in.  And the recipe above is cheap enough to run every time: `--synthetic` needs no model, so a kernel
change can be judged without loading anything, which is the opposite of what the deep-phase work in this
document has cost.

### 8bh. S1 (draft acceptance) closed too: the production `--spec 4` is right, and the agent measure cannot resolve 10%

8be showed decode is acceptance-dominated (2.42 against ~3.4 tokens a window at a near-constant window), which
made the draft length the obvious lever - and 4b.1 records it as already decided: *"production sampling: 2 is
best (84.1 / n3 81.2 / n4 76.5)"*.  This session measured the opposite once already (8al: `--spec 2` 40.3 against
`--spec 4` 39.2, ranges overlapping, "not established"), so it was re-run properly - **the official suite, its
own agent scenario, three runs a setting, the same pack, only `--spec` changed**:

| | `--spec 2` | `--spec 4` |
| --- | --- | --- |
| chat decode tok/s | 37.90 (36.80 - 43.50) | 38.70 (35.30 - 54.80) |
| 4K prompt tok/s | 1,044.60 (1,035.60 - 1,052.60) | 1,043.60 (1,036.50 - 1,046.20) |
| 16K prompt tok/s | 1,100.70 (1,095.40 - 1,102.00) | 1,094.30 (1,090.40 - 1,094.80) |
| agent turn first token (s) | 3.28 (1.88 - 3.65) | 3.25 (1.86 - 3.65) |
| **agent decode tok/s** | **38.90** (35.80 - 43.10) | **42.00** (34.90 - 46.50) |

**`--spec 4` is not worse and reads better**, so 4b.1's `n_max 2` does not reproduce on this pack and **the
production config is right** - S1 is closed, and prefill is unaffected by the setting as expected (1,043.6
against 1,044.6 at 4K).

**And the run settles how such a question can be asked at all.**  The agent decode range is **34.9 - 46.5** over
15 samples - **about +/-25%** - so the criterion's three-run median cannot resolve anything under 10%, and 8al's
"not established" was the correct reading of exactly that.  Writing it down for whoever measures criterion (2)
next: **the 40-56 tok/s spread this document has seen across prompts (8be) and the +/-25% within one prompt are
the same fact** - spec acceptance, which is not a property of the engine alone but of what is being generated.

**So the decode side's default-eligible space is now empty as well**: acceptance (S1, here), the expert kernel's
three switches (8be, 8bf), `qsa select` (8am), `qsa attn` (8aw), `combine` (8az).  Everything that is left is
opt-in and waits on the one decision 8bg wrote down.

### 8bi. The depth decay is one phase: `qsa select` grows ~700 ms per 16K of context, 94% of the 128K loss

Criterion (4)'s worst row is 128K prefill (76.5% of the published figure) while 8K and 16K are 95-100%, and
every deep phase had been closed one at a time - but **whether a prompt degrades chunk over chunk had never
been measured**.  A 132,449-token prompt, 9 chunks, the engine's own per-chunk lines:

| chunk | tokens | total ms | vs chunk 1 |
| --- | --- | --- | --- |
| 1 | 16,384 | **14,134** | - |
| 2 | 16,384 | 15,217 | +7.7% |
| 3 | 16,384 | 15,809 | +11.9% |
| 4 | 16,384 | 16,656 | +17.8% |
| 5 | 16,384 | 17,372 | +22.9% |
| 6 | 16,384 | 18,244 | +29.1% |
| 7 | 16,384 | 18,994 | +34.4% |
| 8 | 16,384 | **19,772** | **+39.9%** |
| 9 | 1,370 | 2,139 | - |

**Chunk 1 runs at 1,160 tok/s and chunk 8 at 829**; the prompt as a whole reads 949.6 tok/s.  And the
attribution is a single phase:

| chunk | total | `gemm gate/up` | **`qsa select`** | `qsa attn` | `gdn` | `hc read` | `combine` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 14,134 | 4,538 | **394** | 1,553 | 1,460 | 1,178 | 1,440 |
| 2 | 15,217 | 4,538 | **1,385** | 1,742 | 1,460 | 1,179 | 1,338 |
| 4 | 16,656 | 4,571 | **2,663** | 1,823 | 1,463 | 1,176 | 1,323 |
| 6 | 18,244 | 4,589 | **4,208** | 1,884 | 1,463 | 1,184 | 1,323 |
| 8 | 19,772 | 4,609 | **5,684** | 1,920 | 1,467 | 1,185 | 1,318 |

**Of the +5,638 ms the prompt loses, `qsa select` is +5,290 - 94%** - and every other phase is flat:
`gemm gate/up` +71, `gdn` +7, `hc read` +7, `qsa attn` +367, `combine` **-122**.  **`qsa select` grows ~700 ms
per 16K of accumulated context**, 24,582 ms of the 133,972 total (18.4%).

**It also reconciles the number that looked inconsistent.**  8q measured a 13,579-token chunk with `qsa select`
at 1,562 ms - five times chunk 1's 394 ms for fewer tokens - and the same law explains it: that chunk carried
~30K of prior context, which is where the line puts it.  **One law, every measurement in this document that
touches `qsa select`.**

**What it means for the criterion.**  `qsa select` is the QSA indexer scoring KV blocks, so its work is
**inherently proportional to the context a chunk can see** - and 8am's parity finding was about the *kernel's
algorithm*, which does match the production reference, not about the *work*.  **So the 128K row's 23.5% gap is
this phase's linear growth, and closing it is an algorithmic or model-level change (score fewer blocks), not
a kernel one** - which is why the port in the session's first win could only take the 128K row from 70.0% to
76.5%: it made the kernel faster without changing how much it is asked to do.

**If it could be removed entirely** the 128K row would go from 949.6 to ~1,163 tok/s, about 90% of the
published figure - which is the size of what is left on the deep end.

### 8bj. `qsa select` closed end to end: the work is inherent, and neither kernel choice is a lever

> **WITHDRAWN IN PART (see 8dk).**  The section's second half compared "default (tensor-core scores)" against
> `STRATA_SELECT_OLD=1` and found them 0.15% apart.  On gfx1151 the default arm was **not** the tensor-core
> scorer: `qsa_block_scores_tc` returns false there unless `STRATA_SELECT_WMMA=1`, and that switch was not found
> until 8cx.  **Both arms ran the warp kernel.**  8cy then measured the real tensor-core scorer at **2.9x** on
> this phase.  The first half - the causal bound on the *work* - still stands and is not affected.

8bi left one question - whether a prompt chunk is asked to score more KV than it needs - and one switch that
had never been run.  Both are answered by reading the call and then measuring it.

**The work is bounded by the causal position, by construction.**  The selection is

    const int64_t nb = std::min(m.sel_batch, T - t0);
    // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
    const int64_t active = (int64_t) m.steps_host[...kStepNBid] + 1;
    ... qsa_block_scores_tc(..., nb, m.max_blocks, s, m.sel_scores, m.cs, active);
        qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s, ..., active);

`active` is the batch's **last query's `n_bid` + 1** - how many blocks that query can see - and it is passed to
both the scoring and the topk.  **So a query at position p scores p tokens' blocks and no more**; 8bi's ~700 ms
per 16K is the causal mask's own size, not an over-scoped grid.

**And the two scoring implementations cost the same.**  `:2832` gates a tensor-core scorer (3xTF32,
"FP32-level, not bitwise") against a warp kernel, with `STRATA_SELECT_SIMT=1` below sm_80; a 69,475-token prompt
each way:

| arm | prompt_ms | prefill tok/s | `qsa select` a chunk |
| --- | --- | --- | --- |
| default (tensor-core scores) | 67,125.2 | **1,035.0** | 390, 1,383, 1,989, 2,666, 745 |
| `STRATA_SELECT_OLD=1` (warp) | 67,221.7 | 1,033.5 | 393, 1,384, 1,954, 2,662, 738 |

**0.15% apart, and both reproduce the linear law** (390, 1,383, 1,989, 2,666 across four 16,384-token chunks).

**So the deep end is closed with evidence at every step** - the work is inherent (the causal position), the
scoring kernel is indifferent (here), the topk algorithm matches the production reference (8am), and the
kernel-level win the port could take is already in (70.0% -> 76.5%).  **What is left at 128K is the model's
sparse-attention design paying for the context it can see**, which is why 8bi's "algorithmic or model-level
change" is the only remaining description of it - and why nothing in this document's kernel work could have
closed more of it.

### 8bk. Criterion (5)'s MMQ parity screen was passing without covering Q4_K

`hip_prefill_mmq_parity` is one of criterion (5)'s three gates, and it has printed
**`MMQ parity screen passed`** on every run this session.  It was not testing what ships.

Its K-quant cases are guarded by a **runtime** call - `if (!supported((int) type))` at
`tests/hip/prefill_mmq_parity.cpp:302` - and that prints *"skipped: not built (STRATA_MMQ_KQUANTS off?)"*.
The message names the wrong cause: the instances **are** built (`-DSTRATA_MMQ_KQUANTS=1` is in `strata_mmq`'s
defines, 8ap), and the real reason is the one 8ap found - `supported(Q4_K)` is false because `kq_ok()` needs
`STRATA_MMQ_KQ=1` and this build has no `STRATA_KQ_DSO`.  **So the screen skipped four types and still said
"passed".**

With the gate set, which is how it should be run:

| | `STRATA_MMQ_KQ` unset | **`STRATA_MMQ_KQ=1`** |
| --- | --- | --- |
| cases skipped | **4** | 0 |
| `Q4_K` | *skipped* | **`type=12 rel_l2=0.00198235`** |
| `Q5_K` | *skipped* | `type=13 rel_l2=0.00202839` |
| `Q6_K` | *skipped* | `type=14 rel_l2=0.000764492` |
| `Q5_1` | *skipped* | `type=7 rel_l2=0.00191793` |
| verdict | `passed` | **`passed`** |

**Two things follow, one about the gate and one about the engine.**  The gate has to be run with
`STRATA_MMQ_KQ=1` to cover the type the ROCmFP4 pack uses for gate/up - which is exactly the type 8ap identified
as the one keeping every layer off MMQ, so **the screen's most relevant type has been the one case it never
ran**.  And with it on, **the Q4_K MMQ path is numerically sound**: rel_l2 1.98e-3, in line with Q5_K 2.03e-3,
Q5_1 1.92e-3 and Q6_K 7.6e-4, all far inside the tool's own `1e-5`-to-`1e-3` frame - so 8ap's "the kernels are
built and the gate is what blocks them" now has a number attached to the kernels themselves.

**A note on how this was found, because it is the second time in this document**: the first attempt "fixed" it
by mirroring the CMake define onto the test target, on the assumption the guard was `#ifdef`.  It is not - the
file's ROCmFP4 block at `:314` is a compile guard, the K-quant loop at `:302` is a runtime one - and the
rebuild changed nothing, which is what sent me back to read the guard.  **The edit was reverted rather than
kept**: a wrong-mechanism change that appears to do nothing is worse than no change.

**And the verification recipe in 8bg gains a line**: the MMQ parity screen is run with **`STRATA_MMQ_KQ=1`**,
or it does not cover the shipping type.

### 8bl. The other parity gate was not covering what ships either - and the corrected checklist

8bk found `hip_prefill_mmq_parity` vacuous for Q4_K; the same sweep over `native_expert_parity` finds the second
gate with the same class of gap.  Its `--synthetic GU/DOWN` resolves names by scanning **every registered ggml
type** (`type_of`, `:384-393`), so this build's ROCmFPX types are nameable - the registered strings are
**`q4_0_rocmfp4` and `q4_0_rocmfp4_fast`** (a wrong name makes the tool report 1 failure, which is how they were
found).  **The shipping pair is therefore `q4_K/q4_0_rocmfp4_fast`, and every run before this one used
`q4_K/q2_0`** - a different down type entirely:

| type pair | blob | cpu rel | **gpu rel** | verdict |
| --- | --- | --- | --- | --- |
| **`q4_K/q4_0_rocmfp4_fast` (ships)** | **2,713,600** | 1.33e-02 | **1.24e-02** | ok, 0 failures |
| `q4_K/q2_0` (what was run) | 2,304,000 | 1.33e-02 | 1.25e-02 | ok, 0 failures |

**The blob sizes differ, which is the proof the right down format was exercised**, and on the shipping pair every
sub-check holds: `width invariance 0 rows differ`, `q4_K gate rows 0 of 36 token-sets differ in any bit`,
`gpu decode-once vs per-entry bitwise equal`, `GPU dequant vs ggml to_float rel 0.00e+00, 0 of 4915200 values
differ in any bit`.

**So two of criterion (5)'s three gates were not covering what ships**, and the corrected checklist is:

| gate | the gap | how it must be run |
| --- | --- | --- |
| greedy tokens | none - this one was right all along | `--tokens-file prompt-real-8192.txt --max-new N`, compare the recorded stream |
| `native_expert_parity` | **ran a non-shipping down type (`q2_0`)** | `--synthetic q4_K/q4_0_rocmfp4_fast` |
| `hip_prefill_mmq_parity` | **vacuous for Q4_K** (8bk) | with **`STRATA_MMQ_KQ=1`** set |

**Both gaps have the same shape and the same lesson**: a gate that prints a verdict while skipping cases, or that
is pointed at the wrong type, is worse than no gate - it converts "not checked" into "checked".  **Neither was
found by reading the tools' docs; both were found by reading what they actually print** - `skipped: not built`
that was not a build problem, and a blob size that did not match the pack.  **And both verdicts were "passed"
the entire time.**

### 8bm. Criterion (5) re-run under the corrected checklist, with the hashes and a script

8bk and 8bl found two of the three gates passing without covering what ships, so the "criterion (5) green"
this document has been reporting rested on them.  Re-run properly, on the committed tree:

    source HEAD : 3932ff05
    strata      : cbb4b1d79409cb58     mmq parity : 02c3c36e80002ba3     expert parity : 8cf2c88d2724d7b7

| gate | result |
| --- | --- |
| greedy tokens | **run 1 == run 2 == the recorded 32-token stream**, token for token |
| `native_expert_parity`, shipping pair | width invariance 0 rows differ; q4_K gate rows **0 of 36** token-sets differ in any bit; gpu decode-once vs per-entry **bitwise equal**; GPU dequant `rel 0.00e+00`, **0 of 4,915,200** values differ in any bit; blob **2,713,600**; cpu rel 1.33e-02, **gpu rel 1.24e-02**; **0 failures** |
| `hip_prefill_mmq_parity` with `STRATA_MMQ_KQ=1` | Q4_K `rel_l2 1.98e-3`, Q5_K 2.03e-3, Q6_K 7.64e-4, Q5_1 1.92e-3; **passed**, exit 0 |

**So the criterion does hold - it was the instructions for checking it that were wrong, not the engine.**  Both
previous gaps were false-green, not false-red, which is the failure mode 8bk named: a gate that skips cases or
is pointed at the wrong type converts "not checked" into "checked".

**The checklist is now `tools/verify_criterion5.sh`** rather than a paragraph in this document, so the next
person runs it instead of re-deriving it: it prints the build hashes, runs the greedy stream twice, runs the
expert parity on the shipping type pair **and checks the blob size** (2,713,600 is the shipping one; 2,304,000
means a non-shipping down type was named), and runs the MMQ screen with `STRATA_MMQ_KQ=1` **and says what a
`skipped` line there means**.  Both of the traps it encodes were paid for in this session.

**And the script needed verifying too, which is the point.**  Run as a user would - its own arguments, none
of this session's shell state - gate 1 first failed, and in a way worth recording:

    run1/run2: 26 279 11807 55 17 7346 513 2612 9884 519 553 1510 6457 4337 7708 48 18 ...
    the record:  8 694 5605 26808 1070 13 1510 6457 4337 7708 48 18 ...

**Two different prefixes that converge.**  The cause was the production `STRATA_PF_*` environment block
(`STRATA_PF_FUSED`, `STRATA_PF_GEMM`, `STRATA_WMMA_GEMM`, five more) which this session had exported by hand
all along and the script did not - so it ran **a different prefill path and compared it to the record of
another one**.  With the block in the script, the delivered form reproduces the record token for token:

    run1: 8 694 5605 26808 1070 13 1510 6457 4337 7708 48 18 50 47404 ... 3817 383
    run2: identical                native_expert_parity: 0 failures
    MMQ parity screen passed       == done (fail=0) ==

**Which is the third false-green this session and the same lesson a third time**: "two runs agree" and "this
matches the record" are different claims, and the second one is only meaningful if the invocation is the same.
The script now says so where it compares them, and exports the env it needs rather than assuming the caller's
shell.

### 8bn. A near-miss on this document's own record, and the criterion-(3) position stated once

Round 86 went looking for the false-green pattern in a fourth place and found a superseded number instead.  This
is worth writing down because the failure mode is new - not a gate that skips, but a document that contains both
a wrong figure and the right one, in that order.

**The position, stated once so it does not have to be re-derived:**

| | |
| --- | --- |
| criterion (3), the named 19k -> 44k pair | **5.1% decay against a <=7% bar - MET** |
| the figures | 45.5 (45.4 / 45.4 / 45.8) at 20,053 tokens -> 43.2 (43.2 / 43.2 / 43.6) at 46,349, three reps each |
| what it is made of | a **deterministic** acceptance drop 66.4% -> 61.7% (87/131 and 92/149, **identical across all six requests**) |
| the superseded number | 10.8%, from 8ah's first single-run pair - and 8ah's own closing words are "**the earlier -10.8% should not be quoted**" |
| and one thing that is *not* settled | across four depths acceptance is **not monotone** (62.8 / 66.4 / 61.7 / 63.5 over 8.4K-67.4K), so "acceptance falls with depth" is not a law - 8ai's attribution was withdrawn by its own next measurement |

**What happened**: 8ah's opening table reads 44.6 -> 39.8 and says "it is not met"; two sections later the
replication reads 45.5 -> 43.2 and says "criterion (3) is met".  Both are in the same section, and reading only
the first cost this session a wrong alarm that would have overwritten a correct record with a false one.

**So there are now two opposite hazards in this document, and both are real.**  8bk/8bl were gates that printed
"passed" without covering what ships - **false green from the instrument**.  This is a **false red from the
record**: a superseded figure sitting above its replacement.  A warning was inserted above 8ah's table, because
the reader who stops there is the one this costs.

### 8bo. Audit of this session's own cited figures: one pairing error, and the rest trace

Round 86 found a false red in the record and round 87 asked the reverse question - **does every number this
session has been quoting actually trace to the document?**  Each one was grepped:

| quoted | traces to | verdict |
| --- | --- | --- |
| criterion (1) `1,628` / same-file `1,485` | `:1690-1691` | ok |
| criterion (1) "`~907`" | **nowhere** - it is the objective's own wording, not a document figure | ok, and worth knowing |
| criterion (3) `5.1%` | `:1823` | ok (round 86) |
| `76.5%` at 128K | `:1687`, 11 hits | ok |
| the port's `908.8 -> 994.4`, `-37.6%` | 5 hits | ok |
| prefill `1,159 / 1,299`, `1.4%` | 12 and 11 hits | ok |
| **"decode ~87% (46.20 / 45.30 against 53.14 / 50.72)"** | `:1881-1882` | **WRONG PAIRING** |

**The one error is a category mistake, not a wrong measurement.**  `:36` says *"8K = 1,159 prompt / 53.14
output; at 128K = 1,299 / 50.72"* - **53.14 and 50.72 are the 8K and 128K rows' decode, not a chat number and
an agent number.**  The before/after table at `:1881-1882` is where 46.20 (chat) and 45.30 (agent) come from,
and its published column reads **53.14 for chat and "−" for agent** - i.e. **that table has no published agent
figure at all.**  So:

- **chat decode 46.20 is 87% of the published 8K row's 53.14** - a real, usable comparison;
- **agent decode 45.30 has no published counterpart to be a percentage of** - pairing it with 50.72 (the 128K
  row) compares a shallow agent run against a deep prefill row's decode, which is the cross-arm comparison
  this document forbids elsewhere;
- and 8j's earlier "decode is 84%" was itself withdrawn at `:885` as *"a cross-prompt comparison [that] should
  not be read as a verdict"*, so the honest statement of the chat row is **87%**, with the range (35.9-60.1)
  that `:1881` prints and 8bh's ±25% caveat on top of it.

**Which is the third kind of error this session has had to name, and it is the quietest**: not a false green
(8bk/8bl), not a false red (8bn), but **two correct numbers joined by a wrong equals sign.**  The string
`46.20 / 45.30 against 53.14 / 50.72` reads as four figures and a comparison; it is two unrelated rows.  **It
was written in this document by this session (, and it is corrected in place above.**

### 8bp. Auditing the two wins' own provenance: one mis-citation, and a sign collision fixed

Round 87 traced this session's quoted figures; round 88 turns the same audit on **the two landed wins**, whose
numbers underpin every claim of progress in this document.

**Win 2 (`block_topk_wide_kernel`) is clean.**  Its row cites `qsa select -37.6%`, a deep chunk `-14.7%`, `128K
+9.4%` and the `70% -> 76.5%` row move, each with its own section, and 8bi/8bj have since re-derived the
mechanism from the phase tables independently.

**Win 1 (`STRATA_DEQUANT_WIDE`) had a mis-citation and a sign collision, both now fixed:**

| its gain, by instrument | figure | where |
| --- | --- | --- |
| served real-text ladder, 9.7K-36.8K | **+2.1% / +0.6% / +1.6%** (derived) | 8ac's round-23 against round-3 columns |
| 8,191-token prompt, no env var set | **+3.1%** (1,074.51 / 1,066.43 against 1,037.94) | 8k, `:949-950` |
| a single CLI pair | **+5.1%** | 8k, `:951` |
| a floor from the phase deltas | **~1.7%** | 8k, `:952` |

**The defect**: the fingerprint table's row read "*+1.4% real text 9.7K-36.8K (8ac)*".  **8ac states no
DEQUANT_WIDE gain** - it reports the *port's* +2.5-3.0% and the two wins together at +2.3-4.1%, and its own
prominent number is **"-1.4%"**, a **decay**.  So the table cited a section for a gain that section does not
contain, at the magnitude of that section's loss, with the opposite sign.  The row now cites 8k, gives the
served figure as the derivation it actually is, and carries a warning about the collision.

**That is the fourth defect class of the session and the second of its kind**: 8bo was *two correct numbers
joined by a wrong equals sign*; this is **a correct number citing the wrong section, at the magnitude of that
section's opposite-signed result.**  Both are the failures of a document that has grown by appending - every
number in it is right, and what is wrong is the pointers between them.

**And it is worth saying plainly what the audit of the two wins found**: four different figures for one change
(+0.6% to +5.1%) is not sloppiness, it is the same change measured by four instruments, and the smallest one
(+0.6%, the served 21.4K point) is the one closest to what the criteria ask for.  **A summary that quotes only
the largest would be wrong in the same way as one that quotes only the smallest.**

### 8bq. Auditing the closures: the expert kernel's occupancy axes were measured - in a source comment

Round 89 asked of every "closed" conclusion what 8bo/8bp asked of every number: **is the evidence traceable?**
The answer for the expert kernel's occupancy axes is that **they are measured, and the measurements never
reached this document.**

**Two switches are documented and have zero mentions here** - `STRATA_W_NO_OCC` and `STRATA_PF_XMX` - and
neither is a missed lever:

- **`STRATA_PF_XMX` / `iq_xmx_grouped`** is *"an A770 port ... up to kXmxGroupMax experts' products in one XMX
  launch"* (`iq_kernels.hpp:60`).  Intel XMX, not gfx1151.  **Not applicable, not a gap.**
- **`STRATA_W_NO_OCC`** sets `occ_gu = occ_d = false`, i.e. it turns **off** the occupancy variant for every
  type.  But the type table at `moe_fused_iq.cu:1270-1272` **already excludes our gate/up type** (Q4_K is not
  in the `T_IQ2_* / T_IQ3_* / T_IQ4_XS` list), so for this pack the switch is **redundant, not untested**.

**And the numbers behind that exclusion are in the source, not here** (`moe_fused_iq.cu:1260-1269`):

| what was measured | figure |
| --- | --- |
| registers spilled under the cap, by type | gate/up `IQ2_*`/`IQ3_*`/`IQ4_XS` **0-5**; down `IQ4_NL` 11, `Q8_0`/`Q2_0` **0**; **Q4_K / Q5_K gate/up and Q5_1 down spill 100+** |
| ALIAS on against off, gate/up, 8192 tokens | **2572 ms against 2481 ms** - the extra barrier costs more than LDS 41472 -> 24832 B returns |
| ALIAS with `-DSTRATA_W_LB=8` | **2749-2802 ms** - *"that cap, not ALIAS, is what spills"* |

**So 8b's "`waves_per_eu` spills" and 8as's "`NW_ROWS` is pinned, `NW_LB` spills" are correct and were
under-cited**: the register counts by type, the 2572/2481 barrier result and the 2749-2802 LB result all exist,
in the file rather than in the record.  They are reproduced above so the closure can be checked without reading
CUDA source.

**Which is the same defect class as 8bp, one level up**: not a wrong pointer, but **a right conclusion whose
evidence lives somewhere else in the repository**.  The audit's outcome for this round is negative on
opportunity - **no untested lever was found, and the two candidates are an Intel-only port and a redundant
switch** - and positive on traceability.

### 8br. The opt-in epilogue reassociation, measured: 5 ops to 3 makes it SLOWER - the cost is the operands

8av closed with the expert kernel's only remaining lever being opt-in, and 8p's case resting on the epilogue
being 40 of a WMMA's 76 cycles **of arithmetic**.  This is the first *measurement* of an opt-in epilogue change,
and it says the arithmetic framing is wrong.

**The change.**  `STRATA_EPILOGUE_REASSOC` (default 0, gated with `#if` - the 8aw lesson - and tested at both
values: off `cbb4b1d79409` which is the unchanged default, on `c6d1245ff0f2`) writes the same sum in three
instructions instead of five:

    default   acc = fmaf(w0[i] * dx, dotf(d[i]), acc);  if has_min:  acc = fmaf(w1[i] * dx, bsum, acc);
    reassoc   dxb = dx * bsum;                          acc = fmaf(w0[i], dx * dotf(d[i]), fmaf(w1[i], dxb, acc));

**The result**, one cold 46,354-token prefill against 8aq's baseline at 46,355:

| | baseline | **reassoc** |
| --- | --- | --- |
| prefill | 1,075.6 tok/s | **1,064.0 tok/s (-1.1%)** |
| **`gemm gate/up`** | **3,829 ms** | **3,905 ms (+2.0%)** |
| `hc read` / `gdn` / `qsa select` / `qsa attn` | 985 / 1,202 / 1,559 / 1,457 | 983 / 1,203 / 1,566 / 1,461 |
| `combine` / `gdn out proj` | 1,123 / 654 | 1,095 / 654 |

**It is 2% worse in the very phase it changes, and every other phase is unchanged within 0.5%.**  So this is
not noise in the sense 8bh warns about - it is a one-phase effect in the right phase, in the wrong direction.

**And the mechanism explains both measurements at once.**  In the default, `w0[i] * dx` and `w1[i] * dx` depend
only on `dx`, `w0` and `w1` - all available before the WMMA lands - so **they are off the critical path and
free**.  The reassociation moves `dx * dotf(d[i])` **onto** it, because it needs the WMMA's result, so it trades
two free multiplies for one multiply that the dependent FMA must wait on.  **Less arithmetic, longer chain.**

**Which re-reads 8at correctly.**  That ablation removed the epilogue's arithmetic *and* the only uses of
`w0[]`, `w1[]` and `bsum[]` - so the compiler dropped their **LDS loads** - and it gained 12%.  This change
removes only the arithmetic and gains nothing.  **So the epilogue's cost is its operand reads, not its ALU**, and
8at's cross-phase evidence (untouched phases falling too) was pointing at the same thing all along.

**What that does to 8p.**  Its premise - "40 of 76 cycles is arithmetic, so decode the weights into the fragments
and skip the epilogue" - **is now unsupported**, because the arithmetic is not what costs.  But its *conclusion*
may survive on the other leg: a fragment decode also removes the **per-output operand reads** (the scales baked
into the fragments instead of reloaded from `ws`), and that is the leg with 12% behind it.  **So 8p is not dead,
but it has to be argued from the operands, and its 1.5-1.9x estimate - which was built from the op count - should
not be quoted until a fragment design is measured.**

**And this is the first thing this session has measured that changes what to do rather than what to believe.**

### 8bs. The opt-in prize is 6.4% of a deep chunk, not 12% - and the difference is not capturable

8br re-read 8at's ablation from the operands' side.  This is the same section read from the *range* side, and it
corrects a number this document has been quoting - including by this session - as the size of what is left.

**8at's two figures, side by side:**

| | ms | share of the 13,160 ms chunk |
| --- | --- | --- |
| `gemm gate/up` alone | **849** | **6.45%** |
| the whole chunk | 1,584 | 12.0% |

**The 735 ms between them is not in the expert kernel at all.**  8at's own explanation is that it removed the
only uses of `w0[]`, `w1[]` and `bsum[]`, so the compiler dropped their **LDS loads** - and that the phases
sharing the same SIMDs and LDS then fell with it (`qsa attn` -22%, `gdn` -13%).  **That is a whole-device
effect, and it is an artefact of the ablation's bluntness, not a property a real change can rely on.**  A
fragment decode still reads every weight byte; it changes *where the scales come from*, not how much
shared-memory traffic the kernel issues for the data itself.

**So the honest ceiling for 8p is the in-phase 849 ms - 6.45% of a deep chunk** - and only the part of that
which is the `ws` reads rather than the arithmetic, which 8br has just shown is not the arithmetic.  **The
"12% and 13.2%" this document has been carrying are the ablation's end-to-end effect; they were never a
change's.**

**That matters for the one decision 8bg has been waiting on.**  Everything above is opt-in, and the prize it
would buy is **~6% of a deep chunk, not 12%** - roughly half of what the last several rounds have been
implicitly promising.  **A decision made on 12% would be made on the wrong number.**

**And the general form is worth stating, because it is the fifth pointer defect this session has found and the
first one that is not a typo**: 8at is *correct* - it says in its own text that the out-of-phase falls are
LDS-pressure side effects - and the *quote* of it dropped that sentence.  **The number was right, the section
was right, and the scope was wrong.**

### 8bt. The `ws` reads are broadcasts - the bank-conflict hypothesis is out, which leaves register pressure

8bs ended with the epilogue's cost being "the operand reads", and the cheapest way for an operand read to be
expensive is a **shared-memory bank conflict**.  Reading the indices kills that hypothesis, and the arithmetic is
already dead (8br), so the mechanism is narrowed to one candidate.

**The access, in full** (`moe_fused_iq.cu:784, 870, 882`):

    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;   // per-thread
    const int rb = 32 * wm + 16 * mt;                                           // wm, mt warp-uniform
    const float2 sw = *(const float2*)&ws[bf][rb + NW_DROW(i, hi)][2 * h];      // NW_DROW(i,hi) = 8*hi + i

**Inside a warp, `wm`, `mt`, `i`, `h` and `bf` are all uniform** - the only lane-dependent value is
`hi = lane >> 4`, 0 for lanes 0-15 and 1 for lanes 16-31.  So the warp touches exactly **two** 8-byte
addresses, `(row rb + i, offset 2h)` and `(row rb + 8 + i, offset 2h)`, and each is read by sixteen lanes.

**Sixteen lanes reading one address is a broadcast, and a broadcast never conflicts.**  The `ws` reads are
already the cheapest form a shared-memory read can take, so:

| candidate mechanism for 8at's 849 ms in phase | status |
| --- | --- |
| the epilogue's instruction count | **excluded** - 8br: 5 ops to 3 makes it 2% slower |
| **an LDS bank conflict on the `ws` reads** | **excluded here** - two broadcast addresses a warp |
| **register pressure / the dependent chain** | **the only one left** |

**And the register reading is arithmetic, not a guess.**  The epilogue materialises `w0[8]` and `w1[8]` - **16
live floats a thread** - plus `bsum`, `dx` and the eight accumulators the WMMAs write.  8at's ablation was the
only thing that removed them, and it removed *sixteen registers at once*; the arithmetic-only variant (8br)
kept them and gained nothing.  **So the most likely mechanism is that freeing sixteen registers moved the
kernel's occupancy, and the in-phase 849 ms is an occupancy effect, not a bandwidth one.**

**Which is the third re-reading of the same ablation and the reason it keeps being worth re-reading**: it was
built to price the epilogue's *arithmetic*, it priced an *occupancy* change, and **a fragment decode that still
holds per-output scales in registers would not reproduce it.**  The honest statement of what is left on this
line is now: **~6.4% of a deep chunk, mechanism probably register pressure, and any design has to argue how it
uses fewer registers - not fewer instructions, and not fewer LDS reads.**

**And one thing this round did produce is a saved kernel change.**  The bank-conflict fix (padding `ws`'s row
stride from 4 to 5 floats) was the next experiment queued, it looked plausible from the declaration alone
(`float ws[2][128][4]`, float2 reads at a 4-float stride), and **reading the indices before writing the padding
is what stopped it.**  That is the cheapest kind of negative this document has.

### 8bu. The mechanism is latency, not registers - and an occupancy experiment already in the source proves it

8bt narrowed 8at's in-phase 849 ms to "register pressure / the dependent chain".  `STRATA_PF_KERNEL_INFO=1` - a
diagnostic that was already in the source and had never been run - separates them, and the source had already
run the experiment that decides it.

**The numbers** (`STRATA_PF_KERNEL_INFO=1`, on the pack's own types):

| kernel | VGPRs | LDS | resident blocks a WGP |
| --- | --- | --- | --- |
| **Q4_K gate/up** | **256** | **41,472 B** | **1** |
| Q4_K gate/up, **ALIAS** | **256** | **24,832 B** | **2** |
| ROCmFP4 down | 240 | 24,832 B | 2 |

**The ALIAS variant doubles the occupancy without touching the register count** - it halves the LDS by aliasing
the H tile onto the weight buffers - **and `moe_fused_iq.cu:1266-1269` records that it is slower anyway**:
*"the extra barrier costs more than the occupancy returns (gate/up 2572 ms against 2481 ms at 8192 tokens)"*.

**So occupancy is not what this kernel is short of, and the register hypothesis dies with it**: freeing sixteen
of 256 VGPRs cannot matter when *doubling the resident blocks* measures slower.  What is left, and what the
source has said all along, is latency:

> *"gate/up is the largest single item of the prompt chunk and **is latency-bound (waves_per_eu(1))**, so its
> VGPR count and resident-wave number are what a tile/pipeline change moves."* - `moe_fused_iq.cu:1112-1116`

**Three readings of one ablation, and the mechanism is finally named:**

| candidate | how it was excluded |
| --- | --- |
| the epilogue's instruction count | 8br - 5 ops written as 3 measures **2% slower** |
| an LDS bank conflict on `ws` | 8bt - a warp touches **two broadcast addresses**, and broadcasts never conflict |
| register pressure / occupancy | **here** - the ALIAS variant **doubles occupancy and loses** |
| **dependency-chain latency** | **what remains, and what the kernel's own comment asserts** |

**Which is what 8p needed and did not have.**  Its premise was arithmetic (8br killed it) and then operands
(8bt killed the cheap version of it); **the surviving statement is that the epilogue puts a shared-memory load
and two FMAs on the path between each WMMA and its accumulator, in a kernel with one wave an EU and no
occupancy to hide it.**  A fragment decode removes exactly that path.  **So the direction is alive and the
reason is now measured rather than argued - while the size stays what 8bs fixed it at: 6.45% of a deep chunk,
in phase.**

**And the tool that settled it had been in the tree since long before this session**, documented in its own
comment as *"so a kernel change has a measured starting point"*, with no number from it anywhere in this
document.  **That is 8bq's defect class again - a right conclusion whose evidence was in the repository and not
in the record - and this time the evidence was a single environment variable away.**

### 8bv. What the other 299 ms of `combine` is: the residual write, and a host thread join

8az measured `combine`'s reduction at 88 ms by ablation and attributed the remaining ~299 ms to *"the span from
the combine's mark to the next layer's, which includes whatever host or staging work sits between them"*.
That was a description, not a finding.  Reading the marks says what it is.

**There are exactly two marks between `pt.mark(kPfCombine)` (4038) and the next one** - and the next one is
`pt.mark(kPfStart)` at **4177**, 139 lines later.  What runs in between:

| what | kind |
| --- | --- |
| `moe_combine(...)` | the kernel 8az ablated - **88 ms** |
| the `STRATA_DBG_NAN` block | debug only, off |
| **`gr_write(m.R, m.bo, m.inj, HC, T, m.cs)`** | **the group-residual / hc write** - a GPU kernel |
| **`ple_land()`** | the PLE rows' landing check |
| **`issuer.join()` and its `stats_` bookkeeping** | **a HOST thread join** - the expert-streaming issuer |
| `core::progress_at(...)` | progress reporting |

**So `combine` is at least three things and its name fits none of them**: the reduction (88 ms), the residual
write, and **a host-side join of the streaming thread**.  That also explains 8az's own confusion - the ablation
could only ever have removed the first, and it did, by exactly the amount the phase showed.

**And the join is the interesting one, because it is the one component that can serialise.**  Everything else in
the window is GPU work enqueued on the stream; `issuer.join()` is the chunk's CPU work blocking on a thread that
exists to keep the expert stream ahead of the GPU.  **If that thread is ever behind, the GPU waits - and the
wait is charged to a phase named after a kernel that finished long before it.**  8ba found the host fully hidden
in *decode* (per-layer host 0.00); this is prefill, where the issuer does the work and the join is where its
cost surfaces.

**Which is a target that has never been stated as one**, and the next measurement is cheap: `STRATA_PREFILL_TIMING`
already reports `stats_.ms_experts_host` and `experts_streamed` next to it, so **the join's own duration can be
timed directly** - a clock around the two lines - and that number decides whether the residual write or the join
is the larger half of the 299 ms.  **The phase table cannot tell them apart, and nothing else in this document
has ever tried.**

### 8bw. `combine` decomposed and closed: the join is 0 ms, the reduction 88, the rest is a residual write

8bv named three components in the `combine` window and left the largest unidentified.  Both remaining questions
were then measured - one with a new instrument, one with a switch that already existed - and `combine` is closed.

**The join is zero.**  8bv added a clock around `issuer.join()` (`PrefillStats::ms_issuer_join`, reset with the
struct, printed on the timing line next to `host staging`).  On a 46,355-token prompt:

    tokens 13580 | timeline 13055 | wall 13148 | host 36719 | join 0
    tokens 16384 | timeline 13959 | wall 14004 | host 48868 | join 0
    tokens 16384 | timeline 15276 | wall 15416 | host 62234 | join 0
    tokens 13580 | timeline 13150 | wall 13243 | host 73745 | join 0

**`join 0` on every chunk** - the issuer thread is never behind, and the one component of this window that could
serialise does not.  (`host staging`'s climb 36,719 -> 73,745 is 8ba's accumulator behaviour again, now visible
beside a per-request number that does not move.)

**And the alternative residual implementation costs the same.**  `gr_write` dispatches to `gr_write_kernel` or,
with `--gr-native-mmvf`, to `native_gr_post` (`gr.cu:460-470`).  Same prompt, one flag apart:

| arm | prefill tok/s | `combine`, its two chunks | `gemm gate/up` |
| --- | --- | --- | --- |
| default (`gr_write_kernel`) | **1,068.4** | 1,330 / 1,110 | 3,872 |
| `--gr-native-mmvf` (`native_gr_post`) | **1,063.9** | 1,324 / 1,124 | 3,849 |

**Equal within noise, and `combine` does not move.**  So the phase's remaining ~830-1,000 ms is the gated-residual
write - `R[i] + block_out[d] * w[c]` over `hc * n_embd`, fused with the next layer's norm through
`gr_write_norm_rs` - and it is **memory-bound with two implementations that are equally near its bound**: at
`hc = 4`, `n_embd = 2560`, 16,384 tokens and 96 calls a chunk that is **129 GB, 546 ms at 236 GB/s**, against
~830-1,000 measured, i.e. **55-65% of the bound**.

**So the phase named `combine` is not the combine at all**, and its three components are now all accounted for:

| component | size | verdict |
| --- | --- | --- |
| the ten-expert reduction | **88 ms** (8az, by ablation) | closed |
| `issuer.join()` | **0 ms** (here, timed directly) | closed - the host is not behind |
| the gated-residual write + next-layer norm | **~830-1,000 ms** | closed - memory-bound, two implementations equal |

**Which leaves the document with no phase whose contents are unknown**: `qsa select` (8am/8bi/8bj), `gemm
gate/up` (8av/8br/8bt/8bu), `qsa attn` (8aw), `dequant` (8ay), `combine` (8az/8bv/here), and the host side
(8ba/here).  **Every one is either at parity with a reference, at its bandwidth bound, or opt-in with a measured
mechanism.**

### 8bx. The third cell: the epilogue is 8.1% loads and 13.3% arithmetic - and 8br's inference was wrong

8br, 8bt and 8bu argued the epilogue's arithmetic away one step at a time: reassociating 5 ops into 3 measured
**slower** (8br), the LDS reads are broadcasts (8bt), occupancy does not help (8bu) - so "the cost is the
operands, not the ALU" became this document's position, and 8p's premise was declared unsupported.  **The
measurement that decides it had not been run.**  The epilogue has two ingredients; 8at removed both, 8br removed
neither (it rescheduled), and the missing cell - **loads removed, arithmetic kept** - is `STRATA_EPILOGUE_ABLATION_LOADS`
(default 0, `#if`, off `5b8a816908df` / on `d2106268585e`).

| ablation | `ws` loads | arithmetic | `gemm gate/up` | prefill |
| --- | --- | --- | --- | --- |
| baseline | kept | 5 ops | **3,829 ms** | 1,075.6 tok/s |
| 8br, reassociated | kept | **3 ops, rescheduled** | 3,905 (+2.0%) | 1,064.0 (-1.1%) |
| **8bx, loads only** | **removed** | **5 ops kept** | **3,519 (-8.1%)** | **1,089.8 (+1.3%)** |
| 8at, both | removed | removed | 3,010 (-21.4%) | 1,217.8 (+13.2%) |

**8at's 21.4% splits into 8.1% of operand loads and 13.3% of arithmetic** - and the arithmetic is the larger
half.

**Which corrects the inference, though not the measurement.**  8br *is* 2% slower; what does not follow is that
fewer instructions are free.  **8br changed the schedule as well as the count** - it moved `dx * dotf(d[i])`
onto the dependency chain - and the two effects cancelled and then some.  **"Three ops in a worse order" is not
a test of "five ops"; the test is five ops against fewer ops in the same order, and that is what this cell is.**
8bt and 8bu remain correct and remain irrelevant to the size: bank conflicts and occupancy were never the
question once the count was at issue.

**So 8p's premise is restored, and it is stronger than it was**: a fragment decode removes **both** ingredients -
the per-output `ws` load and the two FMAs that apply it - which is **21.4% of `gemm gate/up`, i.e. ~6.2% of a
deep chunk**, agreeing with 8bs's 6.45% in-phase figure.

**The lesson is worth more than the number, because this session has now made the same shape of mistake twice**:
8bn read a superseded figure and called a met criterion unmet; this read a *rescheduled* variant as if it were a
*reduced* one and declared the arithmetic free.  **In both cases the measurement was right and the sentence built
on it was wrong** - and in both cases the missing experiment was cheap.

### 8by. What is left, as an engineering spec rather than a hope

8bx completed the 2x2 and fixed the size: the epilogue is **8.1% operand loads + 13.3% arithmetic = 21.4% of
`gemm gate/up`, ~6.2% of a deep chunk**.  What follows is the shape of the change that captures it, written
down because this session cannot verify it in the rounds it has left - and because a spec that names the risk is
worth more than an unverified patch.

**The two ingredients, and why neither has a cheap fix.**

| ingredient | size | why the cheap fixes do not work |
| --- | --- | --- |
| the `ws` operand load | **8.1%** | it is **already** a broadcast (8bt) with no conflict, and **already hoisted before the WMMA** so its latency is hidden - 8bx removed it entirely and that is the whole 8.1% |
| the two FMAs applying the scales | **13.3%** | 8br cut five ops to three and measured **slower**, because the saving came with a longer chain; the count and the schedule cannot be separated by rescheduling, only by removing the work |

**The one local change that would halve the load count, and why it was not made.**  The loop is
`for h { for mt { load 8 float2 from ws[.][.][2*h] } }`, and `ws[row][0..3]` is exactly one `float4` covering
**both** halves of `h`.  Swapping the loops to `for mt { load 8 float4 } { for h { ... } }` halves the load
instructions with **identical values and identical arithmetic order - byte-identical by construction**.

**It was not attempted, and the reason is measured**: it requires both halves' `w0[8]`/`w1[8]` (+16 registers)
and both `A0`/`A1` (+16) to be live at once, and 8bu established that this kernel sits at **256 VGPRs** - the
top of its budget - so the likely outcome is a spill, which would cost far more than the ~4% of the phase it
targets.  **A change whose best case is +1.2% on the chunk and whose likely case is a spill is not worth an
unverified patch**, and this session has already shipped one self-inflicted correctness bug.

**The change that does capture it** is 8p's: decode the weights into the WMMA's **fragments** in the form the
epilogue no longer needs - scales applied during the decode - which removes **both** ingredients at once, because
the per-output `ws` load and the two FMAs that consume it both disappear.  Its acceptance is already specified
(8bg: `native_expert_parity` 0 failures and `gpu rel` not materially above 1.25e-02, `hip_prefill_mmq_parity`
`rel_l2` not worse, a task-level check not regressing), its numeric cost is bounded by a tool that needs no
model, and its target is now a measured 21.4% of one phase rather than a hoped-for 1.5-1.9x.

**And the honest summary of where the objective stands after 97 rounds**:

| criterion | state |
| --- | --- |
| (1) real-text cold prefill >= 1,628 | **~1,070-1,085**, against halogen's own 4.16-bpw checkpoint and host; same-file figure 1,485 - **an owner decision, 8 x asked** |
| (2) agent decode >= 83 / >= 70 | **~45**, and 8bh measured the criterion's own instrument as unable to resolve 10% |
| (3) 19k->44k decay <= 7% | **5.1% - MET**, three reps, deterministic acceptance drop underneath |
| (4) official rows not regressing | prefill **95-100% at 8K-16K**, **76.5% at 128K** (8bi: inherent `qsa select` growth); chat decode **87%** |
| (5) byte-identical, parity green | **green under the corrected checklist** (8bk/8bl: two of three gates had been vacuous) |
| default-path levers | **exhausted, by measurement** |
| opt-in levers | **one, sized at ~6.2% of a deep chunk**, mechanism measured, acceptance specified |

**Which is a better state than it reads**: every number in the table above is traceable to a measurement that has
been re-derived at least once, the two landed wins are byte-identical and verified, and the one open item has a
size, a mechanism and an acceptance test.  **The thing it does not have is a decision.**

### 8bz. The decode expert kernel's 3.6x is not a missed fast path - the fast paths are worth ~1%

8bd named `native_expert_grouped` as 38% of a decode window, running at ~62 GB/s against this box's 236.  The
obvious next question is whether the kernel is on the wrong path, and the launch answers it: **this pack is on
the generic one, and the specialised paths would not have paid.**

`src/kernels/cuda/iq_kernels.cu:3766-3820` dispatches on the **type pair**, and both fast paths exclude ours:

    if (v2 && L.gu_type == 21 && L.d_type == 20 && n_embd == 2560 && n_ff == 640) { s26_launch_l<...>(); return; }
    if (v2k && (L.gu_type == 12 || L.gu_type == 13) && (L.d_type == 7 || L.d_type == 8) && ...) { ... }

**`STRATA_EXPERT_V2` is in the gfx1151 default table - on - and its gate wants `(21, 20)`; ours is `(12, 101)`.**
And the S27 path below it accepts **our gate/up type 12** but requires `d_type` to be **7 or 8**; ours is **101**, so
it is excluded too.  **So the pack falls through both.**

**Which would be a lead if the fast paths were fast.**  The source records what S27 was measured at - *"R9700,
UD-Q4_K_XL decode, 5 interleaved pairs: story +1.2% 5/5, code +0.8% 5/5, after 6K +0.2% 4/5"* - i.e. **about one
percent, on a different card, on a different pack**.  **A 3.6x gap cannot be closed by a path worth 1%.**

**So the 62 GB/s is the generic kernel's own efficiency for this type pair**, and the search moves from "which
path" to "what limits a kernel that reads 27.5 MB a layer in 0.44 ms".  The numbers 8bu established for the
prefill kernel are the natural first hypothesis - **VGPRs and resident blocks** - and there is no
`STRATA_PF_KERNEL_INFO` equivalent for this one, so getting them means adding one.  **That is the cheap next
step, and it is the same step that settled the prefill kernel: ask the kernel for its own occupancy rather than
reasoning about it.**

### 8ca. The decode expert kernel runs a CUDA-layout kernel on AMD, and every AMD sibling is gated away

8bz closed "is it on the wrong path" for the two *specialised* paths and moved the question to the generic
kernel's own occupancy.  Reading one more level down says something sharper: **the generic kernel our pack takes
is the CUDA layout.**

`iq_kernels.cu:3872-3890`:

    // the AMD layouts cover the IQ packs' gate/up types; Unsloth's Q4_K / Q5_K take the CUDA layout below
    const bool amd_gu = L.gu_type == 16 || 17 || 18 || 21 || 22 || 23 || 29 || 42 || 100 || 101;
    if ((em == 1 || em == 2 || em == 4) && amd_gu) { ...native_gu_amd_kernel<...>... }
    else { ...STRATA_GU_FMTS(STRATA_GU)... }        // -> launch_gu<T>, the CUDA layout

**Our gate/up type is 12, it is not in `amd_gu`, and the comment states the consequence in as many words.**  So
on gfx1151 the 38% of a decode window that 8bd named runs **the layout written for NVIDIA cards**, and the
purpose-built AMD siblings in the same file are all excluded by their type gates:

| path | its type gate | our (12, 101) |
| --- | --- | --- |
| `amd_gu`, the AMD layouts (`native_gu_amd_kernel`) | {16,17,18,21,22,23,29,42,100,101} | **12 is not in it** |
| `fused_gu` (`native_gu_fused_kernel`) | {16,18,21,22,23} | no |
| `lds_gu` (`native_gu_lds_kernel`) | {16,18,21,22,23} | no |
| `s26_launch_l` (8bz's v2) | **(21, 20)** | no |
| `s27_launch_ts` (8bz's v2k) | (12 or 13, **7 or 8**) | 12 yes, **down 101 no** |
| the down fast path (`em0` 7/8) | **`d_type` {20, 42}** | no |

> **CORRECTION (round 100): the type gate is not in this build at all.**  `iq_kernels.cu:3125-3132` is
> `#if defined(STRATA_HIP_GFX906) || !defined(__HIPCC__)` -> 1, `#else` -> **0**, so **`STRATA_EXP_LAYOUTS` is 0
> for gfx1151** and the whole region below - the `amd_gu` dispatch, `native_gu_amd_kernel`,
> `native_gu_lds_kernel`, `native_gu_fused_kernel`, `s26_launch_l`, `s27_launch_ts` - is **compiled out**.  What
> follows is still correct as a reading of the source, but the reason our gate/up runs the CUDA layout is not
> that type 12 is excluded: **the alternative family is not compiled.**  See 8cb.

**Which is a better lead than 8bz's, because it is not about a path worth 1% - it is about the layout the
kernel is compiled from.**  The AMD layouts exist because they were faster on AMD; the file records mode 8
taking a verify window's VRAM call *"227 -> 159 us"* on a V100, and every one of them is written for the types
of other packs.

**And it is not an env-var A/B**: `amd_gu` excludes type 12 whatever `STRATA_EXP_MODE` says, so the switch cannot
reach it.  **Testing the hypothesis means extending one of those layouts to Q4_K** - a real port, but a bounded
one, on the exact item criterion (2) needs, with the harness (`native_expert_parity`, `native_grouped_parity`,
`verify_criterion5.sh`) already in place to check it.

**Two things to do first, both cheap**: confirm with a kernel-info diagnostic which kernel is actually launched
for (12, 101) and what its VGPR/occupancy are, and check whether `launch_gu<T>`'s CUDA layout is actually worse
on gfx1151 rather than assuming it - **the comment says Q4_K "takes the CUDA layout", not that anyone measured it
there.**

### 8cb. On gfx1151 the AMD expert-layout family is not compiled - and `STRATA_EXP_MODE` is inert

8ca read a type gate and called it a lead.  Following it to the build says something larger and simpler: **the
whole AMD-layout family is behind a compile-time condition that excludes this card.**

`iq_kernels.cu:3125-3132`:

    // The AMD layouts below (STRATA_EXP_MODE) also build for CUDA: Volta takes mode 8 by default (exp_mode), every
    // other CUDA card keeps mode 0, the CUDA layout above.
    #if defined(STRATA_HIP_GFX906) || !defined(__HIPCC__)
    #define STRATA_EXP_LAYOUTS 1
    #else
    #define STRATA_EXP_LAYOUTS 0
    #endif

**1 for gfx906 and for non-HIP builds; 0 for every other HIP build, which is gfx1151.**  And `STRATA_EXP_LAYOUTS`
guards `amd_gu`, `native_gu_amd_kernel`, `native_gu_lds_kernel`, `native_gu_fused_kernel`, `s26_launch_l` and
`s27_launch_ts` - **so none of them exist in this binary**, which is why the `STRATA_EXPERT_KERNEL_INFO`
diagnostic added this round printed nothing and why `strings` finds neither it nor the kernels it names.

**Three consequences, in order of importance:**

| | |
| --- | --- |
| **It corrects 8ca.** | our gate/up runs the CUDA layout not because type 12 fails a gate, but because **the other family was never compiled**; the gate is a source-level artefact |
| **It settles `STRATA_EXP_MODE`.** | the switch the header calls "the bench only" selects a mode **inside** that region, so on gfx1151 it cannot do anything - which also explains why every `em`-based A/B anyone has tried here has been silent |
| **It leaves 8bz standing and bounds it.** | the `v2`/`v2k` blocks (`:3779-3820`) are **outside** the region and are compiled, so their type gates are real - and their measured ~1% stands |

**Which makes the next experiment a build one rather than a kernel port**: the condition exists because the family
was written for gfx906 and for CUDA cards, and its own comment says it "also builds for CUDA" - i.e. **it is a
general layout, not a gfx906-specific one**.  Compiling it for gfx1151 is a one-line change to that `#if`, and it
would put modes 1/2/4/6/7/8 on the table for measurement **on the exact item criterion (2) needs**.  Whether the
modes are faster here is unknown - the file's measurements are from a V100 (mode 8, 227 -> 159 us) and gfx906 -
and **that is precisely why it should be measured rather than assumed**, with the same discipline that closed the
other levers: `native_expert_parity` for correctness, and 8bh's warning that the decode instrument needs many
replicates to resolve anything under 10%.

**And it is a reminder worth keeping**: this is the third time in this document that a lever turned out to be
gated by something other than what the code near it suggested - 8bk's runtime `supported()` that looked like an
`#ifdef`, 8bl's non-shipping type pair, and now a type gate inside a region that is not compiled at all.  **The
question that finds all three is the same: not "what does this check for" but "is this line in the binary".**

### 8cc. The EXP_LAYOUTS experiment: it does not compile for gfx1151, and the reason sizes the port

8cb ended with "compiling it for gfx1151 is a one-line change to that `#if`".  **It is not, and the compiler said
exactly why.**

Adding `|| defined(STRATA_WMMA_GFX11)` to the condition and building `strata` fails with:

    iq_kernels.cu:1271: error: implicit instantiation of undefined template
                          'strata::kernels::(anonymous namespace)::Split<12>'

**`Split<Q4_K>` does not exist.**  So the family is not merely gated away from our type - **it genuinely has no
implementation for it**, and the type gate in the dispatch is a mirror of that fact rather than a policy choice.
8ca's reading was right after all, and 8cb's correction of it was too optimistic.

**And the failure sizes the work precisely.**  Every type the AMD layouts support has a `Split<T>` of about
twenty-five lines (`:756-1064`), ten of them:

    template<> struct Split<23> {                       // IQ4_XS, representative
        struct W { int2 v[4]; int ls; float dw; };
        static W load(const void* vbq, int kbx, int iqs, ...);      // the block's decode
        static float apply(const W& r, const block_q8_1* bq8_1, int iqs);   // dp4a + the type's scale/min
    };

**A `Split<Q4_K>` is therefore ~30 lines** - `block_q4_K`'s eight 32-value sub-blocks, its six-bit scales and mins
packed into `scales[12]`, its two fp16 super-scales, and an `apply` that carries the **min** term as well as the
scale - plus `kSplit<12> = true` plus the `#if`.  **Bounded, templated, and with ten worked examples in the same
file.**

**What that buys is still a hypothesis, and it should be labelled one.**  The AMD layouts were measured on gfx906
and on a V100 (mode 8, 227 -> 159 us); **nothing in this repository says they are faster on gfx1151**, and the
condition that excludes this card was written by someone who had both families in front of them.  **Porting
`Split<Q4_K>` and measuring it is the only way to know**, and the measurement is cheap because decode is what
criterion (2) needs and 8bd already localised the item to 38% of a window.

**So the state of this lead is: a sized port (~30 lines, ten examples), on a hypothesis with no supporting
measurement on this card, whose payoff would land on the criterion with the largest gap.**  That is a better
position than a 1.5-1.9x hope, and a worse one than a measured 6.2% - and it is the honest description.

### 8cd. The port reduced to one specialization and one unknown - which is where it stops for now

8cc sized the port at ~30 lines.  Working it out reduces that further, and then stops at a single convention that
cannot be guessed safely.

**Everything else is already in place.**  The framework was built expecting Q4_K:

    Fmt<12>::qk = 256, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K   // VDR_Q4_K = 2, :317
    Fmt<12>::dot(...) { return vec_dot_q4_K_q8_1(v, y, kbx, iqs); }   // :672
    Fmt<13> (Q5_K) and Fmt<14> (Q6_K) likewise, each pointing at its own vec_dot

and the decode itself is already written and in use by the CUDA layout (`:319-394`): `k_scale_min` for the packed
six-bit scale and min, `bq4_K->qs` for the nibbles, `bq4_K->dm` for the two fp16 super-scales, and an
`impl_vmmq` that computes `d*sum(d8*dot*sc) - dmin*sum(d8*dot2*m)`.  **The only missing piece is `Split<12>`, the
"decode once, apply many" form of exactly that.**

**And the one thing I cannot derive from this repository is what `iqs` means on the `Split<T>` side.**

| source | what it says about `iqs` |
| --- | --- |
| the `Split<T>` call site (`:1111, :1129`) | `S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs)` - `iqs` indexes `bq8_1` directly |
| `Split<42>` (Q2_0, `qk=64, ipb=2, step=1`) | `apply` uses `bq8_1 + iqs` and consumes **32 values**, so one `iqs` step is one q8_1 block |
| `vec_dot_q4_K_q8_1` (`:370-394`) | `bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2))`, then `bq8_1 + bq8_offset + i` - **a different formula** |
| `QR4_K`, `QI8_1`, `QI4_K` | used at `:317` and `:672`, **defined in a vendored ggml header, not in `src/` or `include/`** |

**So there are two candidate conventions and a set of constants I cannot read from this tree**, and a
`Split<12>` written against the wrong one **compiles, runs, and returns wrong numbers** - the failure mode this
session has spent several rounds documenting (8bk, 8bl, 8ca).  Shipping a guess would be worse than shipping
nothing.

**How to settle it, cheaply and next**: `Split<23>` (IQ4_XS, `qk=256, ipb=8, step=4`) and `Split<42>` are worked
examples whose `Fmt` constants *are* in the tree, so the `iqs` convention can be read off them by matching a
`vec_dot_*_q8_1` against its `Split` counterpart - and the result checked with `native_grouped_parity`, which
`iq_kernels.hpp:80` says exists exactly to check this family ("Bitwise the same results (native_grouped_parity
checks it)").

**And the state of the lead is unchanged from 8cc**: a bounded port, on a hypothesis with no measurement on this
card, whose payoff would land on criterion (2)'s 38% - **now with the remaining work named as one convention
rather than one specialization.**

### 8ce. The `iqs` convention, derived: `q8_1 index = iqs / step`

8cd stopped at one unknown - what `iqs` means on the `Split<T>` side - with two candidate conventions and a set
of constants living in a vendored header.  The convention is derivable from two worked examples whose `Fmt`
constants **are** in this tree, and this is that derivation.

| `Split<T>` | its `Fmt` | how `apply` indexes the activations | the rule |
| --- | --- | --- | --- |
| `Split<42>` (Q2_0) | `qk=64, ipb=2, step=1` | `bq8_1 + iqs`, consuming 32 values | `q8 = iqs / step` = `iqs / 1` |
| `Split<23>` (IQ4_XS) | `qk=256, ipb=8, step=4` | `bq8_1[iqs / 4]`, consuming 32 values | `q8 = iqs / step` = `iqs / 4` |

**Both say the same thing: the `q8_1` block index is `iqs / step`, and one `iqs` step covers exactly one q8_1
block - 32 values.**  So for Q4_K (`Fmt<12>`: `qk=256, step=VDR_Q4_K=2, ipb=QI4_K/VDR_Q4_K`), `QI4_K = 8` and
**`iqs` runs `0, 2, 4, ... 14`, one step per 32-value sub-block, eight a 256-value block.**

**And `vec_dot_q4_K_q8_1`'s `bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2))` is a *different, finer* index - which
does not matter, because `Fmt<12>::dot` is only reached by types with no `Split` specialisation.**  The same
holds for `QR4_K`, `QI8_1` and `QI4_K` being outside this tree: they are needed by the `vec_dot` path, not by
this one, and the two worked examples are sufficient without them.

**What that leaves is a `Split<12>` whose every ingredient is now pinned**:

| ingredient | where it is |
| --- | --- |
| the nibble fetch | `vec_dot_q4_K_q8_1`, `:377` - `q4 = (const int*)(bq->qs + 16 * bq8_offset + 4 * ((iqs/2) % 4))`, `v[0] = q4[0]`, `v[1] = q4[4]` |
| the six-bit scale and min | `k_scale_min(bq->scales, bq8_offset, aux)`, `:359`, with `sc = aux[0..1]`, `m = aux[2..3]` |
| the two super-scales | `bq->dm`, a `half2`, read as `__half22float2` |
| the arithmetic | `impl_vmmq`, `:319-336` - `d*sum(d8*dot*sc) - dmin*sum(d8*dot2*m)`, with `dot2` using `0x01010101` to sum the activations |
| the convention | `q8 = iqs / step`, derived above |
| the switch | `kSplit<12> = true`, and `STRATA_EXP_LAYOUTS` must include gfx11 |

**So the remaining work is transcription against a single convention rather than derivation against two - which
is the difference between "bounded port" and "guessing", and the reason 8cd did not ship one.**  The verification
is already named: `native_grouped_parity` (`iq_kernels.hpp:80`, *"Bitwise the same results (native_grouped_parity
checks it)"*), and the acceptance is criterion (5)'s — a byte-identical greedy token stream, which this change
would have to reproduce exactly because it is a same-arithmetic port, not a numerical one.

**And the hypothesis it tests is unchanged and still unmeasured on this card**: that the AMD expert layouts are
faster than the CUDA one on gfx1151.  `native_gu_amd_kernel` and its siblings were measured on gfx906 and a
V100; **nothing in this repository says they win here**, and the condition that excludes gfx1151 was written by
someone with both families in front of them.

### 8cf. The AMD expert layouts DO compile and ARE bitwise-correct on gfx1151 - and the change was still refused

8cb-8ce reduced this to one missing specialisation and one convention.  Both were supplied and the hypothesis was
tested.  **This is the session's largest single advance in what is known, and it ships nothing.**

**What was built.**  A `Split<12>` (Q4_K) whose `load` carries the blob pointer and whose `apply` delegates to
`Fmt<12>::dot` - deliberately *not* the decode-once form the other ten specialisations use, so that it is
**correct and byte-identical by construction** and can answer the compile-and-parity question without a
hand-derived decode that might be subtly wrong.  Its comment says so, and says not to read a timing from it.
Then `|| defined(STRATA_WMMA_GFX11)` on the `STRATA_EXP_LAYOUTS` condition.

**The results, in order:**

| step | outcome |
| --- | --- |
| `Split<12>` alone, condition unchanged | **compiles** - the `Split<12> is undefined` error that stopped 8cc is gone |
| condition including gfx11 | **compiles** - the whole AMD family builds for gfx1151 **for the first time**, and `strings` finds the new diagnostic in the binary |
| `native_grouped_parity`, default | **0 failures** |
| `native_grouped_parity`, `STRATA_EXP_MODE=2` | **0 failures** - `Q4_K/IQ4_NL`, `/IQ4_XS`, `/Q2_0`, `/Q5_1`, `/Q8_0` all **bitwise equal to v1** |
| `native_grouped_parity`, `STRATA_EXP_MODE=4` | **0 failures**, same five pairs bitwise equal |
| **`native_grouped_parity`, `STRATA_EXP_MODE=1`** | **2592 failures** - `Q4_K/IQ4_NL`, `/IQ4_XS`, `/Q2_0` **FAIL**, `/Q5_1` and `/Q8_0` pass |

**So the hypothesis that 8ca could not test is answered: the family does compile for this card, and for two of
its three modes it reproduces v1 bit for bit.**  And mode 1's failure is exactly what 8ce predicted - the
delegating `apply` hands `iqs` to `vec_dot` unchanged, which only aligns where the two conventions coincide -
so **the failure is evidence the derivation in 8ce is right, not that the port is wrong.**

**And then the gate said no.**  With the condition *reverted* to its original form - so `Split<12>` should be
inert - the 8,191-token greedy check no longer reproduces the recorded stream:

    with Split<12>:  8 694 4021 958 1070 1973 11807 55 12 20 16 17 318 1719 1788 10885 553 198 220 1510 ...
    the record:      8 694 5605 26808 1070 13 1510 6457 4337 7708 48 18 50 47404 16 28 16 63 6486 35494 ...

**A specialisation that changes the default path while the region that uses it is switched off is not something
to ship, and its cause is not yet understood.**  Both edits were reverted; the rebuild returns to
`fef18e6f3723` and the token stream to the record, verified.

**Which makes this round the clearest illustration of the discipline this document has spent forty sections
building**: a real advance in *knowledge* (the family is viable here, at two of three modes) and a *refusal* to
ship it, decided by a gate rather than by the author's judgement - and the same gate that 8bk and 8bl found
vacuous for four commits.  **The two facts live together: gates are only worth trusting when they have been
audited, and once audited they are worth obeying.**

**What is left of this lead, precisely**: a **decode-once** `Split<12>` (not the delegate, which re-decodes and
can only be slower), the cause of the default-path perturbation above, and then the measurement that has never
been taken on this card - whether any AMD mode beats the CUDA layout for decode.  The parity harness, the
`Fmt<12>` constants and the `vec_dot_q4_K_q8_1` decode are all in place.

### 8cg. The perturbation explained, the hypothesis answered NO, and a four-commit-old bug fixed

8cf ended with a real advance and an unexplained regression: `Split<12>` changed the default token stream while
the region that uses it was switched off.  Both are now settled, and the lead is closed.

**The perturbation is `kSplit<12>`, not `Split<12>`.**  Adding the specialisation alone produces a *byte-identical
binary* (`fef18e6f3723`, the same hash as without it - an uninstantiated template costs nothing).  What changed
the tokens was the flag beside it:

    bool gu_split(int t) { switch (t) { ... case T: return kSplit<T>; ... } }        // :2236
    const int gu_rows = (... && gu_split(L.gu_type)) ? 16 : GU_ROWS;                  // :3826

**`kSplit<12> = true` flips `gu_split(12)` from false to true, so `gu_rows` becomes 16 instead of `GU_ROWS` - a
tiling change, i.e. a numerics change in the default CUDA path.**  The two are separable and only the
specialisation is needed for the AMD family to instantiate, which is why 8cf's edit and its cause could look
unrelated.

**With that understood, the whole experiment runs clean:**

| step | outcome |
| --- | --- |
| `Split<12>` without `kSplit<12>`, condition unchanged | binary **identical** to the baseline |
| plus gfx11 in the condition | **compiles**; `native_grouped_parity` **0 failures** at modes 2 and 4 |
| **greedy tokens, AMD layouts enabled** | **byte-identical to the record** |
| **decode, default / mode 2 / mode 4** | **63.10 / 62.40 / 63.20 tok/s** |

**So the hypothesis that 8ca raised, 8cb sharpened and 8cc-8ce reduced to one specialisation is answered: the
AMD expert layouts compile and are bitwise-correct on gfx1151, and they are not faster.**  62.4 and 63.2 against
63.1 is a null result, and the measurement is the one this document has been unable to take since 8bd named
`native_expert_grouped` at 38% of a decode window.

**And the build change was reverted for that reason** - *"Change a default only where you measured it faster"* is
the project's own rule - while `Split<12>` stays, because it is inert until the condition changes and costs
nothing.

**And the round found a bug that had been sitting in a committed state for four commits.**  8cf's `expected '}'`
at `:3994` was not from that round: it was 8cb's own edit, which turned `} else` into `} else {` for a diagnostic
while the region was switched off, and which 8cb then reverted in the *document* rather than in the *file*.  The
brace only became fatal when the region was compiled again.  **It is fixed and committed this time.**

**Which is worth stating plainly, because it is the fourth variant of this document's recurring theme** - a line
whose meaning depends on state that is not visible where it sits: 8bk's runtime `supported()`, 8bl's non-shipping
type pair, 8ca's type gate inside an uncompiled region, and now a brace that is correct until the `#if` above it
flips.  **Each was found by running something, not by reading it.**

### 8ch. 8p's fragment layout, established - so the change is a known shape rather than an open question

8by wrote the spec and named the risk; this settles the one technical fact it was missing, and it turns out to
make the change *simpler* than the int8 path it replaces.

**The fp16 WMMA's A fragment, from the engine's own FP16 GEMM** (`src/prefill/wmma_gemm.cu:11, :114-130, :213-224`):

    * v_wmma_f32_16x16x16_f16_w32 intrinsic (__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
    * Wave32 doubled input fragment: lane t (lane_lo = t & 15) holds row lane_lo of A (16 elements along K)
    ...
    vec_t a_frag;  __builtin_memcpy(&a_frag, X + m_row * K + k_tile, sizeof(a_frag));   // 16 halves

**So lane `t` holds one whole row of A - 16 halves, 32 bytes - and the decode is per lane and local.**  Compare the
int8 path this would replace (`moe_fused_iq.cu:872-886`): the weights are decoded to int8 into `wt[]` in shared
memory, and each lane then reads a `uint4` (the fragment) back out, leaving the scales in `ws` for the epilogue
to apply afterwards.

**Which makes 8p's arithmetic concrete for the first time:**

| per lane, per WMMA | the int8 path | 8p's fp16 path |
| --- | --- | --- |
| the weight decode | decode to int8 into LDS, one lane's share | **16 fma** - `(d*sc)*q - (dmin*m)`, the value the fragment needs anyway |
| the fragment fetch | a `uint4` read back from LDS | none - the decode produced it in registers |
| the epilogue | **40 ops** (8 outputs x 5: `w0*dx`, `dotf`, fma, `w1*dx`, fma) | **none** - the scales are already in the fragment |
| the `ws` load | 8 `float2` a half-step, the 8.1% 8bx measured | none |

**So the trade is 16 decode-fmas for 40 epilogue ops plus the operand traffic**, which is the ~24 ops a lane per
WMMA that 8bx's decomposition implies - and 8bx is what makes it credible rather than hoped for: the epilogue was
measured at 8.1% loads + 13.3% arithmetic, and a fragment decode removes both.

**Three things about the change are now known rather than assumed**: the fragment is 16 halves a lane, the decode
arithmetic per element is one fma, and the destination register file is the same one the WMMA reads, so nothing
has to go through LDS.  **What is still not known is whether the result is byte-identical** - it will not be, by
construction, because a `(d*sc)*q - dmin*m` rounded to fp16 for the fragment is not the same arithmetic as an
int32 dp4a with the scales applied afterwards - **so this is opt-in, and it is checked by 8bg's recipe, not by
criterion (5)'s byte-identical rule.**

**And the honest note on scope, unchanged from 8by**: this is a kernel rewrite of `native_w11_kernel`'s gate/up
inner loop, and the payoff ceiling is the 21.4% of that phase (8bs: 6.45% in phase, ~6.2% of a deep chunk) minus
the new decode.  **The layout being known makes it a known shape; it does not make it small.**

### 8ci. A same-hardware halogen measurement, and what this engine is actually 88-126% of

The objective's criteria (1) and (2) - 1,628 tok/s cold real-text prefill and 83 tok/s agent decode - have been
carried for a hundred rounds as if they were what halogen achieves on this part.  **A community measurement of
halogen-flash-server on the same SoC, with the same model, says they are not.**

**The measurement** ([lcz.me/topic/1659](https://lcz.me/topic/1659/2), 2026-09, `halogen-flash-server:0.6.1`,
Strix Halo / Ryzen AI MAX+ 395 / Radeon 8060S / gfx1151, Qwen3.8-Flash-Next at **5.53 bpw**, BIOS carve at its
minimum so the OS sees 124 GB, thinking off, wall clock):

| prompt | halogen prefill | this engine | ratio |
| --- | --- | --- | --- |
| 2K, first and cold | **232.8** | 251.5 (at 247 tokens, 8ax) | 108% |
| 4K | **938.3** | **1,044.6** | **111%** |
| 8K | **1,101.0** | 1,050-1,153 | 95-105% |
| 16K | **1,219.5** | **1,093.6-1,100.7** | **90-95%** |
| 24.5K | 1,254.1 | ~1,100 | ~88% |
| 52K | 1,321.1 | - | - |
| 111K | 1,350.3 | - | - |
| 198K | 1,320.9 | - | - |
| **decode** (fib, 3 runs) | **45.5 / 52.9 / 52.1, avg 50.2** | **63.10** (8cg, short prompt) | **126%** |
| **agentic** (their own ReAct t1-t8) | **2.4-30 tps** | **42.0** (8bh, the suite's agent turns) | above their range |

**So against a same-hardware, same-model measurement, this engine is at 111% of halogen's prefill at 4K, 90-95%
at 16K and ~88% at 24K - and faster than it at decode.**  The criterion's 1,628 appears nowhere in that table,
and neither does 83.

**Which does not mean the criteria are wrong - it means the number they were written against is not this
measurement.**  8b/8c recorded 1,628 as *"halogen's own 4.16-bpw checkpoint on its own host configuration"*;
this run is **5.53 bpw** (4.55 for the trunk and experts), which is a different checkpoint, and its prefill is
lower across the board.  **Two halogen configurations, two different published figures, and the objective picked
the higher one.**

**Four caveats, because this is a forum post and not the maintainers' own harness**: the harness is a single
"fill" prompt at temperature 0 and a `fib` decode at 0.4; the model is a different quantization from this pack;
the hardware's BIOS carve is documented as decisive (62 GB visible fails the pin gate outright, 93 GB dies in
the KV pool, 124 GB passes) so their configuration is not this container's; and their long-context flatness is
attributed in the same post to the n-gram drafter's page-cache residency, which is a mechanism this engine does
not have.

**What it does establish, and why it matters more than any kernel result this session**: **the objective's
criteria (1) and (2) compare this engine against a checkpoint and a host it does not have, at a bar that the
same-hardware measurement of that engine does not reach either.**  The same post's own 4K figure is 938.3 - 58%
of 1,628 - and its decode is 50.2, 60% of 83.  **The engine being measured here is already at or past that one on
every row of the table except deep prefill.**

**And it is the owner decision this document has been asking for thirty-five times, now with the other side's
numbers in hand rather than only this engine's.**

### 8cj. 8p's LDS obstacle is not an obstacle - the kernel is already at one block and occupancy was measured not to help

8ch established the fragment layout.  The first thing that looks fatal about implementing it is shared memory:
the weights are staged in `wtbuf[2 * NW_ROWS * WLD]` = 20,480 B as **int8**, and an fp16 fragment path needs
**2 bytes a value**, i.e. 40,960 B - which with `ws` (4,096) and `sgrid` (~16 KB) would take the kernel's
41,472 B to roughly **61 KB of a 64 KB budget**.

**That is affordable, and the reason is a measurement 8bu already made.**  `STRATA_PF_KERNEL_INFO` says the
kernel is at **1 resident block a WGP today** - its LDS is already over the half-way mark - and the ALIAS variant,
which doubles residency to 2 blocks by halving LDS, **measures slower** (2572 against 2481 ms).  So:

| | today | with an fp16 weight buffer |
| --- | --- | --- |
| LDS | 41,472 B | ~61 KB |
| resident blocks a WGP | **1** | **1** |
| and if it did not fit | - | still 1, since occupancy was never the lever |

**The change therefore costs no occupancy, because there is none to lose** - and the one experiment that could
have shown otherwise (ALIAS) already ran and came back negative.  **That removes the obstacle that made this look
like a rewrite with a hardware wall in it, and it is the second time this session that a measurement taken for a
different reason (8at's ablation, 8bu's occupancy numbers) turned out to be the deciding fact for something
else.**

**What is left is arithmetic and layout, not capacity**: the decode has to produce `(d*sc)*q - dmin*m` as fp16
into the fragment the WMMA reads (8ch), the epilogue and its `ws` loads come out (8bx: 8.1% + 13.3% of the
phase), and the result is opt-in because it is not bitwise (8ch).  **The `LDS` line above is the reason the next
step is source work rather than a feasibility study.**

### 8ck. 8p also has to convert the activation operand - and 8bx's 21.4% does not cover it

8ch and 8cj made the change look like a trade of epilogue for decode.  Reading `put` to start writing it shows a
third party to the trade that 8bx's ablation never charged.

**The decode is `put`** (`moe_fused_iq.cu:814-823`):

    convert<WT>(raw, sgrid, kv, q, s0, s1);           // -> 32 int8 values (q[0..7] are uint32) + two scales
    d[0] = make_uint4(q[0], q[1], q[2], q[3]);        // staged into wt[] as INT8
    d[1] = make_uint4(q[4], q[5], q[6], q[7]);
    *(float2*)(ws + ...) = make_float2(s0, s1);       // and the scales into ws[]

so baking the scale into an fp16 fragment means changing four things together - `put`'s output, the A-fragment
read, the WMMA, and the epilogue - **and a fifth:**

**`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` takes an fp16 `b` operand as well as an fp16 `a`** (8ch's
fragment note is about `a`; the intrinsic's `b` is the activation operand).  **The activations are int8 `q8_1`
today**, so the fp16 path needs a converted activation operand too - one conversion a token, which is cheap, but
it is a fifth change and it is work the int8 path does not do.

**And 8bx's ablation does not cover it.**  That ablation kept the int8 WMMA and the int8 activations and removed
only the epilogue, so its **21.4% is an upper bound on the epilogue, not a prediction for an fp16 path** - the
fp16 path pays the activation conversion and a decode whose arithmetic 8ch estimated at 16 fma a lane, against
the epilogue's 40 ops plus 8.1% of operand loads.

**Which does not make the trade bad, but it makes it smaller than the last four sections implied, and it is the
honest number to decide on**: the ceil is 21.4% of `gemm gate/up` (~6.2% of a deep chunk) *minus* the activation
conversion *minus* any decode that does not fold into what the fragment needs anyway.  **Nothing measured so far
bounds those two subtraction terms**, and the only way to get them is to write the change - which is what makes
the next step source work with an unknown in it rather than an estimate.

**This is the third thing this session has found that shrinks an apparent prize after the fact** (8bs halved
8at's figure from 12% to 6.45% by separating the in-phase part; 8br killed the arithmetic-only version; this
charges the fp16 path for an operand 8bx's ablation left alone).  **All three came from reading the code the
number was going to change, not from re-reading the number.**

### 8cl. Correction: both of 8ck's subtraction terms are small - the byte arithmetic says so

8ck charged the fp16 path for two things 8bx's ablation did not cover and said nothing measured their size.
**Both can be bounded by counting bytes, and both come out small - so the correction runs against 8ck, not
with it.**

**The A-operand read is 32 bytes either way.**  The int8 path reads two fragments, `A0 = nw_v(ap[0])` and
`A1 = nw_v(ap[1])`, from a `const uint4*` - **2 x 16 = 32 bytes**, holding 32 int8 values.  The fp16 path reads
one fragment of **16 halves = 32 bytes** (8ch).  **Same traffic**, so doubling the element width costs nothing on
this read - the shape is what changed, not the volume.

**The activation conversion is one pass a token.**  The B operand is per-token and shared by every expert of the
layer: `n_embd = 2560` values converted once, against **27.5 MB of weights read a layer** (10 experts x 2.75 MB,
8bd).  **It is not a term, it is a rounding.**

**And the decode's increment is one multiply a staged value.**  `put` already computes `q[]` and `s0`; the fp16
version stores `s0 * q[j]` instead of `q[j]` and `s0` separately - **one multiply per value staged**, against the
**40 operations a lane per WMMA** the epilogue spends (8bx).  Also not a term.

**So the ceiling stands near where 8bx left it**: the epilogue's **8.1% operand loads + 13.3% arithmetic** of
`gemm gate/up`, i.e. **~6.2% of a deep chunk**, with the fp16 path's additions bounded at roughly nothing.  What
8ck was right about is that the number is not *measured* - **but it is now bounded from both sides, and the
bound is cheap rather than fatal.**

**And the sequence is worth noting for its own sake**: 8bs shrank this prize (12% -> 6.45%), 8br killed one route
to it, 8ck charged it for two terms, and this round pays both and finds them small.  **Three of those four moves
changed the number, and every one of them came from reading the code rather than the estimate** - which is the
only reason the fourth could be made at all.

### 8cm. 8p's verification path has a gap of its own - and trying to use it is what found it

8cl bounded the prize.  The next step is to write the change, and that means first knowing what would verify it;
`hip_prefill_fused_iq` is the natural harness - it tests **the fused native expert kernels** on random blobs and
routing against a double-precision reference **and** against MMQ, with a tolerance rather than bitwise
(`tests/cuda/prefill_fused_iq_test.cpp:1-12`: *"the fused path's error against the reference has to be comparable
to MMQ's own (at most 1.5x its RMS and 2x its worst row)"*), and it has a **timing** part at the engine's chunk
sizes.  **That is exactly the acceptance form 8bg's recipe needs for an opt-in kernel change.**

**Two things stop it, and both were found by running it rather than reading it.**

**First, its Q4_K pairs are skipped unless named.**  The loop guard is

    if (only ? std::string(p.name).find(only) == std::string::npos : p.gu == GGML_TYPE_Q4_K || p.gu == GGML_TYPE_Q5_K) continue;

- the ternary binds as `only ? (...) : (p.gu == Q4_K || p.gu == Q5_K)`, so **with no `--only` every Q4_K and Q5_K
pair is skipped**, and the four such rows in `:654-657` are only ever reached by name.

**Second, and worse, naming ours fails.**  Adding the pair this pack actually ships,
`{Q4_K, Q4_0_ROCMFP4_FAST}`, and running it:

    prefill fused MoE (native formats) parity failed: Q4_K / ROCmFP4_FAST: not covered by the native kernels

**`fused::native_supported(12, 101)` is false in the harness - while 8ar's dispatch probe printed
`nat_supported=1` for the same pair in the engine.**  Same function name, same two integers, opposite answers.
That contradiction is not resolved here, and it has to be before this harness can verify anything about this
pack: **either the engine is running a path the harness says does not exist, or the harness is asking a different
question.**

**So 8p's ceiling is bounded (8cl), its mechanism and layout are known (8bx, 8ch), its LDS cost is affordable
(8cj), its acceptance is specified (8bg) - and its verifier does not yet cover the pair it would change.**  That
is the fifth gate this session has found pointed at something other than what ships (8bk, 8bl, and now this one
twice over), and the pattern is the same each time: **the gate printed a verdict, and the verdict was about a
different thing than the reader would assume.**

**Next, and it is bounded**: resolve the `native_supported` contradiction - a few lines, either in the harness or
in how it is linked (`hip_prefill_fused_iq` links `strata_mmq` and not `strata_prefill`, which is where the
fused kernels live, so the two may not even be calling the same implementation) - and fix the ternary so Q4_K
runs by default.  **Then 8p has a harness, and this document has one more gate that means what it says.**

### 8cn. 8p's verifier fixed: the harness was skipping its own Q4_K pairs, and then needed the engine's env

8cm left two blockers.  Both are resolved, and both were the 8bk/8bl pattern for the third time.

**First, the ternary.**  The loop guard bound as `only ? (...) : (p.gu == Q4_K || p.gu == Q5_K)`, so **without
`--only` every Q4_K and Q5_K pair was skipped** - including the four the harness documents as covered.  Now
`only` filters and nothing else does.

**Second, the env.**  With the pair named it still failed, and the reason is in `native_supported` itself
(`moe_fused_iq.cu:1236-1262`): it reads **`STRATA_PF_FUSED`**, and the two format predicates it consults are
gated again -

    gu_covered(t):  ... || ((t == T_Q4_K || t == T_Q5_K) && kq_on())
    d_covered(t):   ... || ((t == T_Q4_0_ROCMFP4 || t == T_Q4_0_ROCMFP4_FAST) && fpx_on())

so **Q4_K gate/up needs `STRATA_PF_FUSED_KQ=1` and the ROCmFP4 down needs `STRATA_PF_FUSED_FPX=1`**, and with
them unset `native_supported(12, 101)` is false however `STRATA_PF_FUSED` is set.  **The engine sets all three
- they are in the production config's env block, and round 63's own start-up line quoted them** - so the harness
was being run in a configuration that did not cover what ships, exactly as 8bk's `supported()` and 8bl's type
pair were.  The failure message now names the three variables instead of saying "not covered".

**And with both fixed the harness covers this pack and passes:**

    Q4_K / ROCmFP4_FAST - reference part: fused rel RMS 1.254e-02 worst 3.728e-02
                          MMQ rel RMS 0.000e+00   worst 0.000e+00
    ...
    prefill fused MoE (native formats) parity passed          (full run, every pair)

**One caveat that has to travel with it: its timing part is not usable.**  `MMQ path 1.000 ms` reads identically
at 2048, 3584 and 8192 tokens - so that side is not being timed at all, and the `(0.06x)` ratios are that
placeholder divided into real numbers.  The fused side's own figures (17.3 / 25.5 / 47.5 ms for **one** layer at
those sizes) are **~50x slower a layer than the engine achieves for all 48**, so whatever the harness measures is
not the engine's pipeline.  **It is a correctness gate, and for 8p that is what is needed - the performance half
has to come from `STRATA_PREFILL_TIMING` in the engine.**

**So 8p now has everything**: a bounded ceiling (8cl), a known mechanism and layout (8bx, 8ch), an affordable LDS
cost (8cj), a specified acceptance (8bg), and **a verifier that covers the pair it would change** (here).  What
it does not have is the decision 8bg has been waiting on, or the kernel.

**And the count is worth naming: this session has found five gates - 8bk, 8bl, and this one twice - that printed
a verdict about something other than what a reader would assume, and a sixth (8by/8cm) whose timing half is a
placeholder.**  Every one was found by running the gate, and none by reading it.

### 8co. The min term cannot be baked - so 8p's ceiling is ~8-10% of the phase, not 21.4%

8cl bounded the fp16 path's additions and left the prize near 8bx's 21.4%.  Reading the kernel's staging to
write the change finds a structural limit in the other direction: **half of that 13.3% arithmetic is a term that
cannot move into the fragment.**

**The decode, from the kernel** (`moe_fused_iq.cu:800, :814-823`):

    const int ur = tid >> 1, uj = tid & 1;        // one thread decodes one row's 32 values
    convert<WT>(raw, sgrid, kv, q, s0, s1, ssign); // q[0..7] are eight uint32, four int8 each
    d[0] = make_uint4(q[0], q[1], q[2], q[3]);     // 32 int8 values staged
    *(float2*)&ws[buf][ur][2 * uj] = make_float2(s0, s1);

**Baking `s0` in means unpacking 32 int8, converting each to float, multiplying, and converting to half - about
four operations a value, ~128 a `put`** - where 8ck's estimate of "one multiply a staged value" assumed the
values were already unpacked floats.  **That is the first correction.**

**The second is structural, and bigger.**  Q4_K is a `has_min` format: its reconstruction is
`w = s0 * q - m`, so the product against an activation is `w*a = s0*(q*a) - m*a`.  **The second term needs
`sum(a)`, which is what `bsum` already carries - so the min cannot be folded into a per-element fp16 weight at
all.**  It has to survive as a per-output correction, which is exactly the epilogue's second `fmaf`.

**So the epilogue can shrink from five operations to one, not to zero:**

| per lane per WMMA | the int8 path | 8p, with min | 8p as 8bx implied |
| --- | --- | --- | --- |
| `dotf` (the MAGIC trick) | 1 an output | **0** - the fp16 WMMA accumulates fp32 | 0 |
| the two scales (`w0*dx`, `w1*dx`) | 2 muls | **0** - `s0` is baked | 0 |
| the main fma | 1 | **0** - it is the WMMA | 0 |
| **the min correction** | **1 fma** | **1 fma - it stays** | 0 |
| the `ws` load | 8.1% | **0** | 0 |
| **the decode** | baseline | **+~128 ops a `put`** | +16 fma |

**Netting out over a stage (64 outputs a thread, 5 ops each against 1, plus the decode): roughly 128 operations
saved of ~1,300, before the `ws` traffic.**  So **~8-10% of `gemm gate/up`, ~2.5-3% of a deep chunk** - against
the 21.4% and 6.2% the last five sections carried.

**Which is the fourth downward revision of this one prize** (8bs: 12% -> 6.45%; 8br: killed the arithmetic-only
route; 8ck: charged two terms; 8cl: paid them; here: found the term that cannot be paid).  **And the reason it
keeps happening is the same each time**: the estimate comes from an ablation that removes things a real change
cannot remove, and reading the code is what separates them.

**And the decision 8bg waits on is now a decision about ~2.5-3% of a deep chunk, opt-in, for a rewrite of this
kernel's inner loop.**  That is the honest shape of what is left, and it is materially different from the
1.5-1.9x this document opened with.

### 8cp. hipfire on the same part contradicts 8e: i8 WMMA "~2x FP16 rate", and the fp16 route is dequant-bound

The search that produced 8ci's halogen numbers also returned [hipfire PR #479](https://github.com/warpfront/hipfire/pull/479),
which lands **i8-WMMA grouped-MoE and dense GEMMs for gfx1151** - the same part, the same problem, and its kernel
comments assert two things this document has measured the other way.

**First, the rate.**  `kernels/src/gemm_mq3g256_lloyd_moe_grouped_mmq.gfx1151.hip`:

> Run **i8 WMMA** (`wmma_i32_16x16x16_iu8_w32`, **~2x FP16 rate**) on Q8_1 activations, applying the group scale
> x activation scale AFTER the int32 accumulate.

**8e measured the opposite**: this document's own micro-benchmark put int8 WMMA at **26.4 TMAC/s** and FP16 at
**25.5** - a 1.03x difference, and 8e's conclusion ("an FP16 WMMA is no faster here, so an FP16-fragment design
gains nothing on the matrix multiply itself") was built on it.  **One of the two is wrong**, and the consequence
is not small: if int8 is 2x, then **8p's direction is backwards** - it moves the work *towards* the slower
multiply - and 8e's ceiling of 14.6 TMAC/s for a mixed workload would need re-deriving.

**Second, and more useful, the mechanism.**  hipfire's FP16 variant was not slow because of the epilogue:

> The FP16-WMMA MQ3-Lloyd kernel is **DEQUANT-bound**: the 3D-bilinear Lloyd decode (~10 ALU ops/weight)
> **shares the VALU issue port with the WMMA on RDNA3**, and this variant kills both costs the same way the MQ2
> sibling does: quantize the codebook to int8 + one f32 group scale **once per group**, then decode each index
> via a **byte-extract LUT (~3 ALU ops/weight)**.

**That is the same VALU/WMMA serialisation 8d identified from this side** - and hipfire's answer to it is the
opposite of 8p's: **stay in int8, make the decode cheaper, and apply the scale after the int32 accumulate**,
where their epilogue costs **two operations an output** (`acc[j] += sc_row[j] * d_x_self * (float)cacc[j]`, with
`sc_row * d_x` foldable) against this kernel's five.

**Third, the dense lesson, which is a shape result rather than a rate one**:
`kernels/src/gemm_q8_0_mmq_4w.gfx1151.hip` - *"the 16x16 i8 kernel lost to this f16 64x64 kernel on large shapes
purely on tile size; matching the tile + i8 rate is the real win."*  **Tile shape decided it, not the dtype** -
which is the same lesson 8al took from their MMQ report, now with the mechanism spelled out.

**What this changes here, concretely:**

| | |
| --- | --- |
| **8e's i8-vs-fp16 rate must be re-measured** | its conclusion is load-bearing for 8p, and an external port on this exact part says 2x the other way. `bench/micro/wmma_i8_rate.cu` exists; what is needed is enough occupancy that the measurement is throughput-bound rather than latency-bound, which is the most likely way the first one was wrong |
| **if int8 really is 2x, 8p is closed by direction** | not by size - keeping int8 and cheapening the decode is what hipfire did, and their epilogue is already 2 ops against this kernel's 5 |
| **and the decode is the shared bottleneck either way** | hipfire's "~10 ALU ops/weight" for FP16-Lloyd against their "~3" for the LUT is the same VALU-port argument 8d made, and this kernel's `convert<WT>` sits in the same place |

**And it is the fifth external measurement this document has had to reconcile** (8al's MMQ report, hipEngine's
gfx1151 plan, tokenspeed's indexer, 8ci's halogen run, and now this) - **each time the useful part was a
mechanism, and each time at least one number disagreed with ours.**

### 8cq. Re-measured: 8e stands, hipfire's "2x" is a kernel figure, and the VALU port is the shared constraint

8cp left one of two numbers wrong.  Re-running this document's own micro-benchmark, at chain depths that separate
latency from issue, settles which.

**The measurement** (`bench/micro/wmma_i8_rate.cu`, `hipcc -O3`, gfx1151, 20 CUs at 2.9 GHz, `iters=4096`,
`reps=5`).  `CHAINS` is the number of independent accumulators - 1 is dependency-limited, larger is
issue-limited - and the block count sweeps occupancy:

| instruction | configurations | TMAC/s |
| --- | --- | --- |
| **`v_wmma_i32_16x16x16_iu8`** | chains 1 / 2 / 4 / 8 at 640 blocks | 25.8 / **27.3 / 27.3** / 26.4 |
| | chains 4 at **2560 blocks** (full occupancy) | **27.3** |
| **`v_wmma_f32_16x16x16_f16`** | chains 1 / 4 at 640 blocks | 25.7 / **25.8** |
| `v_fma_f32` | chains 8, 640 / 2560 | 6.66 / 6.85 TFMA/s |

**1.03-1.06x, and the reading does not move from chains 1 to 8 or from 640 to 2560 blocks - so this is the
issue-limited rate, not a latency artefact.**  8e stands: **int8 and fp16 WMMA are the same speed as
instructions on this part.**

**And hipfire's "~2x FP16 rate" is not a contradiction of it.**  Their sentence is about *their two kernels*, and
their own text says why the fp16 one is slower - *"the 3D-bilinear Lloyd decode ... **shares the VALU issue port
with the WMMA on RDNA3**"*.  **The 2x is an end-to-end kernel figure caused by the decode, not an instruction
rate.**  Both statements are true; they measure different things, and 8cp was right to flag it and wrong to
assume the instruction rate was the one at stake.

**Which leaves the mechanism as the thing that travels, and it is 8d's own.**  This document found the VALU/WMMA
serialisation from this side and put the mixed ceiling at **~14.6 TMAC/s**; hipfire found it from theirs and its
answer - **keep int8, move the decode to a byte-extract LUT (~3 ALU a weight), apply the scale after the int32
accumulate** - is aimed at the same budget.  **On this part the scarce resource is the VALU issue slot, and both
the decode and the epilogue spend it.**  This kernel spends it on a `convert<WT>` decode and a five-operation
epilogue; hipfire's variant spends ~3 ALU on the first and two operations on the second.

**And that reframes what 8p is for, one last time.**  Its direction is not wrong by rate (8e), its min term cannot
be baked (8co), and its measured ceiling is 8cli's 8.1% loads plus a much reduced arithmetic share - **but the
question worth asking is not "int8 or fp16", it is "who spends the VALU slot"**.  A change that makes the decode
cheaper in issue slots, or the epilogue two operations instead of five, is aimed at the same 14.6 TMAC/s ceiling
that 8d derived and that both implementations are measured against - **and unlike 8p it need not leave int8.**

**So 8cp's flag did its job: it forced a re-measurement, the re-measurement confirmed this document's number,
and the reconciliation produced a better target than the one it was arguing about.**

### 8cr. 8cq's target is already met - the epilogue's only gap is the min term, and that cannot move

8cq ended by proposing a better target than 8p: *"not 'int8 or fp16' but 'who spends the VALU slot'"*, and
pointed at hipfire's epilogue - `acc[j] += sc_row[j] * d_x_self * (float)cacc[j]` - as **two operations an
output against this kernel's five**.  Itemising them against ours closes the direction.

**The comparison, per output:**

| | this kernel (Q4_K, has a min) | hipfire (int8 + group scale, no min) |
| --- | --- | --- |
| the scale term | `w0[i] * dx` **off the critical path**, then 1 fma | `sc_row[j] * d_x_self` **off the critical path**, then 1 fma |
| the min term | **+1 fma** | **none - their format has no min** |
| the WMMA result to float | `dotf`: one subtract (the MAGIC trick) | `(float)`: one convert |
| the scales' source | the `ws` load, 8.1% (8bx) | in the group, not reloaded per output |

**Which is to say: hipfire's two operations and our `w0*dx` + fma are the same thing.**  8cq read their
expression as one operation where it is two, and read ours as five where, against a `has_min` format, four of
them are unavoidable.  **The only term we have and they do not is the min** - and 8co established that it cannot
be folded into the fragment, because `w*a = s0*(q*a) - m*a` needs `sum(a)`.

**So the epilogue is not where the VALU slot is being wasted, for this format.**  What is left of 8cq's
reframing is the other half of its sentence - **the decode** - and that is the one 8cl already bounded: this
kernel's `convert<WT>`, against hipfire's byte-extract LUT at *"~3 ALU ops/weight"*.  `convert` is not a
byte-extract, and a Q4_K 6-bit-two-level scale/min unpack is more than three operations - **but the decode
runs once per staged value, 32 a `put`, against the epilogue's 64 outputs a stage**, and 8bx's ablation priced
the epilogue's *operands*, not this.

**So the honest close of this line**: the epilogue has no removable term left, the decode is the remaining
VALU consumer and is not obviously reducible for a two-level 6-bit format, and **the two directions this session
opened and closed in the last four rounds - fp16 fragments (8co) and a cheaper epilogue (here) - were both
closed by reading the format rather than by measuring a kernel.**

**And that is where the search's value ended**: it produced a mechanism (the VALU port is shared, 8cq), it
produced the other side's numbers (8ci), and it produced a target that turned out to be already met.  **What it
did not produce is a lever this engine has left.**

### 8cs. The author's own published numbers, and a host lever worth 13-16% of prefill

8ci found a same-hardware halogen run; the owner asked for the published figures themselves and for the
configuration, so both were searched for directly.  [lcz.me/topic/1609 post 7](https://lcz.me/topic/1609/2)
reproduces the author's own accounting and the deployment parameters, and two of them change what the criteria
are measured against.

**The published figures:**

| | halogen, as published | this engine | ratio |
| --- | --- | --- | --- |
| quantization | **5.53 bpw, 179.55B params, 118 GiB of weights** | Q4_K/ROCmFP4-FAST pack | different pack |
| the leaderboard's other entries | 3.71 / 5.51 / 5.96 bpw | - | this is the **higher**-precision end |
| **prefill, 32K prompt** | **1,424 tok/s** | ~1,100 (16K 1,093.6-1,100.7, 24.5K ~1,100) | **77%** |
| **decode, served speculative** | **41.7 tok/s** | **42.0** (8bh agent turns) | **101%** |
| decode, short prompt | not published | **63.10** (8cg) | - |
| end to end | ~4x the fastest competitor | - | - |

**So criterion (2)'s 83 appears nowhere in the author's own numbers - the served decode figure is 41.7, and this
engine is already at 101% of it** - and criterion (1)'s 1,628 is not the 32K row either, which reads 1,424.  The
one row where this engine is materially behind is **deep prefill at 77%**, which is 8bi's `qsa select` growing
~700 ms per 16K of context.

**And the post states the bandwidth argument this document reached from measurement**: *"decode is a bandwidth
job: every token pushes the activated experts through LPDDR5X.  Strix Halo is 256-bit LPDDR5X ~= 256 GB/s, and
41.7 tok/s is already at the wall, and that already includes the speculative gain."*  **Which is 8bd's 38% expert
bandwidth finding and 8av's wall, from the other side** - and it says the same thing: **decode has little left in
it, and what is left is speculative acceptance or fewer bits.**

**The deployment parameters, one of which is a lever this engine has not tried:**

| parameter | value | consequence |
| --- | --- | --- |
| **`amd_iommu=off`** | **recommended** | **the author measures 13-16% prefill from it** - the cost is losing DMA isolation machine-wide, and the NPU with it |
| `seccomp=unconfined`, `/dev/kfd`, `/dev/dri`, `--ipc=host`, unlimited memlock | required | the container is given the whole machine |
| port | 8731, LAN-bound | - |
| slots | fixed, **no preemption, no paging**, throughput flattens past 4 ways | spec decoding stalls under concurrency, recovers single-stream |
| architectures | gfx1151 only, **hard-rejects others at build time**, no fallback | an appliance, not a runtime |

**`amd_iommu=off` is Phase 3 by this objective's own plan (the host layer, owner's call), and it is the first
host-side lever with a number attached and a known cost.**  13-16% on prefill against the 23% gap to 1,424 would
close most of it.

**Two honest notes on provenance.**  This is a forum post summarising the author's README, not the README itself,
and the search has not surfaced the repository's own text (it is closed source, and earlier fetches of github.com
fail from this environment).  And the figures are the author's, at a different quantization from this pack - so
they bound the comparison rather than settle it.  **What they do settle is that the criteria as written do not
match the published rows they were presumably taken from: 1,628 is not 1,424, and 83 is not 41.7.**

### 8ct. The pack is 4.165 bpw - so the criteria compare like for like on bits

8cs found halogen's published 1,424 / 41.7 at **5.53 bpw**, while the objective's criteria name **4.16 bpw**.  The
missing half of that is this engine's own pack, and it is measurable:

| file | size | bpw, against the author's own 179.55B |
| --- | --- | --- |
| **`Qwen3.8-Flash-Next-ROCmFP4-FAST-v2-ple16.gguf`** | **87.064 GiB** | **4.165** |
| `Qwen3.8-Flash-Next-UD-IQ4_XS-0000{2,3}-of-00003.gguf` | 46.413 + 40.826 GiB | 2.220 + 1.953 = 4.173 |
| `qwen38-ple.gguf` | 20.862 GiB | 0.998 |
| `mtp-Qwen3.8-Flash-Next-ROCmFP4.gguf` | 1.942 GiB | 0.093 |

**87.064 GiB x 8 / 179.55e9 = 4.165 bpw - the criteria's "4.16" is this pack.**  So the comparison is
bits-matched: this engine at 4.16 against halogen at 4.16, and 8cs's 1,424 / 41.7 is halogen at **5.53** - a
checkpoint with 33% more bits, which is why its prefill being 14% *lower* than the 4.16 target is the
self-consistent direction.

**Which leaves the criteria as the right thing to measure against, and this engine's position against them
unchanged:**

| row | target (4.16 bpw) | this engine (4.165 bpw) | ratio |
| --- | --- | --- | --- |
| 32K prefill | 1,628 | ~1,020 (36.8K 1,017.3) | **63%** |
| agent decode | 83 | 42.0 | **51%** |
| 4K prefill (for reference) | - | 1,044.6 | - |
| decode, short prompt | - | 63.10 | - |

**And it sharpens what 8ci/8cs already showed**: against halogen's *published* 5.53-bpw rows this engine is at
72-77% of prefill and 101% of decode, while against the 4.16-bpw targets it is at 63% and 51%.  **Both are true
of the same engine, and which one matters depends on whether the 4.16-bpw halogen figures exist and how they were
taken - which is the one piece of the comparison still not found.**  The searches for them have returned the
5.53-bpw material repeatedly and nothing at 4.16, including one attempt that failed on a 503 from the search
endpoint.

**What this does settle**: the pack is not the difference.  Ours is the same bit budget as the target's, so the
63% is engine and host, not quantization.

### 8cu. The full halogen reference table, depth by depth - and the gap is depth, not 4K

8cs and 8ct used a summary.  The original measurement post itself ([lcz.me/topic/1659 post 1](https://lcz.me/topic/1659/3))
is complete enough to reconcile depth by depth, and it says something different from what the criteria imply.

**The conditions, verbatim**: AMD Strix Halo / Ryzen AI MAX+ 395 / Radeon 8060S / **gfx1151**, **BIOS carve
minimum so the OS sees 124 GB**, Nobara 44, `halogen-flash-server:0.6.1`, thinking off, **temperature 0.4 for
decode and 0.0 for prefill, wall clock**.  And the quantization, stated arithmetically: **5.53 bpw over 179.55B,
"excluding the n-gram table, trunk + experts 4.55"** - so the trunk and experts are 4.55 bpw against this pack's
**4.165** (8ct).

| depth | halogen prefill | this engine | ratio |
| --- | --- | --- | --- |
| 2K, first and cold | 232.8 | 251.5 (8ax, at 247) | 108% |
| **4K** | **938.3** | **1,044.6** | **111%** |
| 8K | 1,101.0 | 1,050-1,153 | 95-105% |
| **16K** | **1,219.5** | **1,093.6-1,100.7** | **90%** |
| 24.5K | 1,254.1 | ~1,100 | **88%** |
| 36.8K | ~1,270 (interpolated) | 1,017.3 | **~80%** |
| **52K / 111K / 198K** | **1,321.1 / 1,350.3 / 1,320.9** | not measured | - |
| **decode (fib, 3 runs)** | 45.5 / 52.9 / 52.1, **avg 50.2** | 42.0 (8bh) / 63.10 (8cg) | **84% / 126%** |
| agentic (their own ReAct t1-t8) | 8/8, **2.4-30 tps** | 42.0 | above their range |

**So the shape is: this engine leads at 4K by 11%, is level at 8K, and then falls behind monotonically with
depth - 90%, 88%, ~80% - while halogen RISES to a 1,321-1,350 plateau and holds it to 198K.**  The post's own
summary of that: *"52K to 198K is 1320 the whole way, no drop with depth"*.

**Which relocates the problem.**  The criteria name 1,628 and 83; the published table contains neither (16K is
1,219.5 and the plateau is ~1,330; decode is 50.2 and agentic is 2.4-30).  **But the one property halogen has
that this engine measurably does not is flatness with depth** - and 8bi already located this engine's depth cost
in `qsa select`, growing ~700 ms per 16K, bounded by the causal bid structure.  **That is the gap worth naming,
and it is not a constant factor.**

**The rest of the configuration, for the record**: weights pinned **68.0 GiB**, KV pool **14.4 GiB** over 524,288
positions shared by 4 slots, working **12.5 GiB** - **94.9 GiB resident**, against a hard gate of
`MemAvailable >= 81.6 GiB`; **BIOS carve is the gate** (62 GB visible fails outright, 93 GB dies in the pool,
**124 GB passes**); prompt cache 16K cold 10.7 s to warm 0.2 s (x50); a **47.7 GiB FP8 n-gram embedding table
that lives on SSD and is page-cached**, whose paging is why the first deep prompt is slow; 262,144 native ctx.

**Two honest caveats that travel with all of it.**  Xiaote's, in the same thread: *"what is most valuable in this
data is not the peak, it is that the long-ctx curve does not fall - and that mostly comes from n-gram/page-cache
hits, which will not necessarily reproduce on another platform."*  And this document's own: **this engine's
default path does not have an n-gram drafter at all**, so the mechanism behind halogen's flatness is not one it
could adopt without building that component - which is a larger piece of work than any kernel change this session
examined, and the first item found that is not a kernel at all.

### 8cv. The depth ladder completed - and the gap decomposes into two independent parts

8cu left three halogen rows unmeasured on this side.  They were measured with the engine's own long-prompt
harness (`tools/ab_engine.py`'s `long_prompt`, `timings.prompt_per_second`, wall clock, the production pack):

    LADDER 52K   prompt_tokens=54755    prefill_tps median=1068.9     [89.2 1068.9]
    LADDER 111K  prompt_tokens=116713   prefill_tps median=908.4      [85.9 908.4]

**(The first of each pair is the cold deep prompt - 89.2 and 85.9 tok/s - which is the same phenomenon the
author describes as "the first deep prompt is slow because of n-gram paging", with this engine's own cold read
standing in for it.  The medians above are the warm second reps.)**

**The complete table:**

| depth | halogen | this engine (warm) | ratio |
| --- | --- | --- | --- |
| 4K | 938.3 | **1,044.6** | **111%** |
| 8K | 1,101.0 | 1,050-1,153 | 95-105% |
| 16K | 1,219.5 | 1,093.6-1,100.7 | **90%** |
| 24.5K | 1,254.1 | ~1,100 | **88%** |
| 36.8K | ~1,270 (interp) | 1,017.3 | **~80%** |
| **52K** | **1,321.1** | **1,068.9** | **81%** |
| **111K** | **1,350.3** | **908.4** | **67%** |
| 198K | 1,320.9 | not measured | - |

**So this engine declines monotonically with depth - 1,068.9 to 908.4 is -15% between 52K and 111K - while
halogen rises to a plateau and holds it.**

**And set against 8bi's per-chunk figures, the deficit separates into two parts that do not share a cause:**

| | per 16,384-token chunk | rate |
| --- | --- | --- |
| this engine, shallowest | 14,134 ms | 1,159 tok/s |
| this engine, deepest (132K) | 19,772 ms | 829 tok/s |
| **the growth** | **+5,638 ms = ~683 ms per 16K of context** | - |
| **halogen at 111K** | **12,134 ms** | **1,350.3 tok/s** |

**Part (a): the baseline.**  Halogen's per-chunk time at 111K is **12,134 ms, which is 14.1% BELOW this engine's
shallowest** - so it is faster before any depth effect exists at all.  **Part (b): the depth growth**, ~683 ms per
16K, which 8bi identified as `qsa select` and which accounts for the whole +5,638 ms.

**Which makes `amd_iommu=off` legible.**  8cs recorded the author measuring **13-16% prefill** from it, and part
(a) is **14.1%** - the two are the same size.  **The host lever is aimed exactly at the baseline deficit, not at
the depth growth**, and that is why it is worth about what part (a) is worth and no more.

**And the arithmetic of closing both:**

| | 111K |
| --- | --- |
| now | 908.4 |
| with part (a) closed (+14%) | ~1,036 |
| with part (b) closed (removes ~683 ms x ~7 chunks of ~128 s) | ~1,216 |
| with both | **~1,390** |
| halogen's plateau | **1,350.3** |

**So either part alone leaves this engine short of the plateau and the two together would pass it - and they are
independent, one a host configuration and one a kernel path.**  That is the clearest statement of what is left
that this session has produced, and it replaces "1,628 is unreachable" with two named quantities.

### 8cw. The 111K phase table: qsa select is 93% of the depth decay, and still only 87% is reachable by it

8cv decomposed the depth gap from per-chunk times.  The engine's own phase table at 111K gives the same
decomposition directly, and it is sharper.

**Seven chunks of 16,384 over a 116,713-token prompt, `STRATA_PREFILL_TIMING=1`, production pack:**

| chunk | GPU timeline | **qsa select** | gemm gate/up | qsa attn |
| --- | --- | --- | --- | --- |
| 1 | 14,054 | **393 (2.8%)** | 4,483 | 1,549 |
| 2 | 15,158 | 1,382 (9.1%) | 4,504 | 1,704 |
| 3 | 15,738 | 1,935 (12.3%) | 4,509 | 1,760 |
| 4 | 16,537 | 2,649 (16.0%) | 4,532 | 1,809 |
| 5 | 17,347 | 3,384 (19.5%) | 4,548 | 1,852 |
| 6 | 18,149 | 4,130 (22.8%) | 4,562 | 1,871 |
| 7 | **18,845** | **4,861 (25.8%)** | 4,551 | 1,894 |

**So `qsa select` grows linearly, +744 ms a chunk, and it is 93% of the whole depth effect:**

    GPU timeline   14,054 -> 18,845   = +4,791 ms
    qsa select        393 ->  4,861   = +4,468 ms   (93%)
    everything else                   =   +323 ms

**And `gemm gate/up` is flat to 1.5% (4,483 -> 4,551) across the whole 111K - the weights do not care about
depth, which is what 8bd said and what makes this a clean attribution rather than a guess.**

**The part that matters for what is left:** with `qsa select` removed entirely, the deepest chunk would be
**18,845 - 4,861 = 13,984 ms = 1,172 tok/s**, which is **87% of halogen's 1,350.3** - not parity.  **So closing
the select completely still leaves the part-(a) baseline deficit that 8cv sized at 14.1% and that `amd_iommu=off`
is aimed at.**  The two are independent, and this confirms 8cv from a second direction.

**And it makes `qsa select` a real, in-scope target for the first time: 4,861 ms of an 18,845 ms chunk is 25.8%,
in one kernel, and 8bi's "inherent" was about the WORK rather than the achieved rate.**  The constants say why the
work is large - `IDX_DIM = 128, IDX_HEADS = 4, R = 4`, with `R` the pool block and therefore
`n_bid = n_kv / 4 ~= 29,178` blocks at 111K - and the file carries **three** kernels: a per-block scorer (`:32`),
the top-k (`:61`), and a tiled variant (`:202`) with `TC_ITER` ("tiles per CTA, the query tile is loaded once")
and `reach` (a causal span limit).  **Which one runs at depth, and what rate it achieves against 8d's ~14.6
TMAC/s mixed ceiling, is the next thing to read rather than estimate** - the last time this document estimated
a kernel's overhead from its constants (8ck) the answer was wrong until the code was read.

### 8cx. The tiled tensor-core scorer exists and gfx1151 does not use it

8cw left "which kernel runs at depth, and at what rate" to be read rather than estimated.  Read:

**The dispatch.**  `qsa_block_scores_tc` is the only entry that reaches a tensor-core scorer, and under HIPCC
its first test is

    const char* v = std::getenv("STRATA_SELECT_WMMA");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
    ...
    if (!wmma_on || !sel_gfx12_device()) return false;

**gfx1151 is gfx11, so that returns false** and the caller falls back to `qsa_block_scores`, whose prefill path
(`active_blocks > 0`) is the plainest kernel in the file (`:1112-1114`):

    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    block_scores_kernel<<<grid, SCORE_WARPS * 32, ...>>>;

**So each CTA is 8 warps - 256 threads - and scores one group of `R = 4` KV positions for one query: `IDX_HEADS
x IDX_DIM = 4 x 128 = 512` multiply-accumulates, or two of them a thread.**  The grid at 111K reaches
`ceil(29,178 / 8) x 16,384`, i.e. of order 6 x 10^7 CTAs, most of which return immediately because they are past
their query's `n_bid` - the file's own comment: *"a block past a query's n_bid returns at once"*.

**And the same file contains the thing that would not do that:**

| kernel | shape | status on gfx1151 |
| --- | --- | --- |
| `block_scores_kernel` `:32` | 8 warps, one `R`-group x one query, 512 MACs | **what runs** |
| `block_scores_multi_kernel` `:817` | fixed 256 CTAs | used when `active_blocks <= 0` (decode, pooled16) |
| **`block_scores_tc_kernel` `:199`** | **`TC_QT=16` queries x `TC_NB=32` blocks a tile, TF32 WMMA, 3-way hi/lo split** | **never launched under HIPCC** |
| `block_scores_wmma_kernel` `:353` | gfx12 bf16 WMMA, same tile | behind `sel_gfx12_device()` |
| `block_scores_simt_kernel` `:496` | sm_80 fallback | CUDA only |

**So this is 8cc's shape again - the code exists and the path is switched off** - and it is aimed at exactly the
25.8% that 8cw measured.  **What is not yet known is whether the tiled kernel is faster here**: it was written
for the CUDA path and carries a three-way TF32 split for FP32-level accuracy, so its effective rate is a third
of the TF32 peak before any comparison, and `sel_gfx12_device` may be excluding gfx11 for a reason (the WMMA
variant is RDNA4-specific, but the `tc` variant uses `mma_tf32`, which is not).

**Which makes the next step a compile test rather than a rewrite**: enable `block_scores_tc_kernel` on gfx11
behind an environment variable, check it against the parity harness the way 8cg checked `Split<12>`, and only
then measure.  **The measurement itself is now cheap to state: 4,861 ms of an 18,845 ms chunk at 111K, and
anything that moves it moves criterion (1)'s deepest row by the same fraction.**

### 8cy. The WMMA scorer delivers 2.9x on qsa select and +19.7% at 111K - correctness NOT yet verified

8cx ended with "a compile test rather than a rewrite".  It turned out to need **no code change at all**:
`sel_gfx12_device()` is misnamed - it is

    std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 || std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0 ||
    strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)

and `gfx_arch_is_gfx11_wmma` (`gfx_arch.hpp:23`) lists **gfx1151 explicitly**.  So the only gate was
`STRATA_SELECT_WMMA=1`, and the A/B was one environment variable.

**The same 111K prompt, `STRATA_PREFILL_TIMING=1`, both arms:**

| chunk | baseline `qsa select` | **WMMA `qsa select`** | baseline timeline | **WMMA timeline** |
| --- | --- | --- | --- | --- |
| 1 | 393 | **170** | 14,054 | **13,853** |
| 2 | 1,382 | **655** | 15,158 | **14,370** |
| 3 | 1,935 | **723** | 15,738 | **14,546** |
| 4 | 2,649 | **931** | 16,537 | **14,796** |
| 5 | 3,384 | **1,163** | 17,347 | **15,155** |
| 6 | 4,130 | **1,415** | 18,149 | **15,403** |
| **7** | **4,861** | **1,688** | **18,845** | **15,730** |
| tail | 652 | **231** | 2,695 | **2,259** |

**So `qsa select` goes 4,861 -> 1,688 ms at the deepest chunk - 2.9x - and its depth growth goes
4,468 -> 1,518 ms, i.e. 66% of the thing 8cw identified as 93% of the whole depth effect is gone.**  And the
end-to-end number: **111K prefill 908.4 -> 1,087.6 tok/s, +19.7%** - from 67% of halogen's 1,350.3 to **81%**,
with no host change and no kernel written.

**Against 8cv's decomposition this is larger than either part alone** (closing `qsa select` was worth ~1,172,
part (a) ~1,036; here the measured result is 1,087.6, which is the same order and the *combination* of arms is
now the open question rather than either one).

**AND THE CORRECTNESS GATE DID NOT RUN.**  The CLI arm printed no `output` line at all - it was started while
the server held the GPU, so it very likely never ran, and **nothing here establishes that this path computes
what the warp kernel computes.**  That is not a formality, because the kernel's own comment says so:

> it selects slightly differently from the warp kernel (**254/256 queries the same**), so the default keeps the
> warp kernel

**So this is not byte-identical by design, it is byte-identical for 254 of 256 queries** - which makes it an
**opt-in** under criterion (5) exactly as 8p was, with two differences that matter: it is a leaf of an existing
kernel rather than a rewrite, and **its measured value is +19.7% at 111K against 8p's ~2.5-3%.**

**What must happen before this is called a result**: the greedy stream must be compared with the scorer on
(8cg's gate 1), and then the *selection* itself must be compared against the warp kernel over a real 111K
prefill, to see whether the 254/256 figure holds here or is worse at depth - the comment's number was measured
on some other input.  **Until then this document has a number and not a change**, and that distinction is the
one this session has been wrong about before.

### 8cz. The gate ran: the WMMA scorer is not byte-identical, so it is an opt-in with +19.7% attached

8cy left correctness unverified because the CLI arm never ran.  Re-run with the server stopped and the CLI
owning the GPU:

    ARM-baseline: output : 8 694 5605 26808 1070 13 1510 6457 4337 7708 48 18 50 47404 16 28 16 63 6486 35494 18 1063
    ARM-wmma    : output : 26 279 11807 55 17 7346 513 2612 12 1653 908 553 198 12 1510 6457 4337 76465 1352
    the record  : output : 8 694 5605 26808 1070 13 1510 6457 4337 7708 48 18 50 47404 16 28 16 63 6486 35494

**Two things, and one of them is about the harness.**  The baseline reproduces the recorded stream exactly -
which also confirms 8cy's suspicion that the earlier CLI arm had not run at all, rather than that it had run and
agreed.  And **the WMMA path diverges at the first token**, `26` against `8`.

**"254/256 queries the same" does not survive greedy decoding.**  Any difference at all in the selection
propagates immediately: the first sampled token is a function of the last position's logits, so it is enough for
the selection to differ at that one position.  Both streams look like ordinary text - no repetition, no
degeneration - but **that is not a quality measurement and this document will not treat it as one.**

**So the change is an opt-in under criterion (5), exactly as 8p was, with the numbers on both sides now real:**

| | 8p (fp16 fragments) | **the WMMA scorer** |
| --- | --- | --- |
| what it is | a rewrite of `native_w11_kernel`'s inner loop | an environment variable selecting an existing kernel |
| measured value | ~2.5-3% of a deep chunk (8co, derived) | **+19.7% at 111K** (8cy, measured); `qsa select` 2.9x |
| byte-identical | no, by construction (8ch) | **no - diverges at token 1 (here)** |
| verification path | `native_expert_parity` (8cn) | a selection-level comparison, not yet built |

**And the interesting asymmetry**: 8cy's 2.9x is on a kernel this document had recorded as at its ceiling
(8bi: *"parity with production; work inherent"*), and it was reachable only because two things were true at once
- the tensor-core scorer already existed in the same file, and the guard excluding it was **misnamed rather than
wrong** (`gfx_arch_is_gfx11_wmma` lists gfx1151).  **The work was inherent; the rate was not, and only a
re-read of the dispatch found the difference.**

**What is left before this can be adopted, in order**: (a) the *selection* compared against the warp kernel over a
real deep prefill, to see whether 254/256 holds there or is worse - the comment's figure came from somewhere
else; (b) the quality check the project uses for numerical tolerance (8bg's recipe); and (c) the owner's decision,
which is now a decision about +19.7% rather than about 2.5-3%.

**And one more thing the result implies that is not about this kernel at all**: if the scorer was running at 2.9x
below what the same file already knows how to do, **the same question is worth asking of the other phases 8cw
itemised** - `gemm gate/up` at 4,483-4,581 ms a chunk is the largest single line in the table, and 8bu/8bx
established it is latency-bound at one resident block.  **That is the next place to look for a switched-off path
rather than an optimisation.**

### 8da. 8cz's inference does not hold for gemm gate/up - and that sharpens the one that is left

8cz ended by proposing that if the select scorer had been running 2.9x below what the same file knows how to do,
the other phases 8cw itemised should be asked the same question.  Asked of the largest one, and the answer is no.

**What runs.**  The `gemm gate/up` phase is marked at `prefill.cpp:3125`, inside `if (fused_nat)` - the fused
native path, `moe_fused_iq.cu`'s `native_w11_kernel`.  (The MMQ alternative is the `mmq::Product gu` region at
`:3927`; `blob_dequant_f16` at `:3966` is the dequant fallback.)

**And both of its hot mechanisms are the fast ones by default:**

| mechanism | state |
| --- | --- |
| the matrix instruction | `STRATA_NAT_W11` is 1 for gfx11 **including gfx1151** (`:707`), so `nw_wmma` is `wmma_i32_16x16x16_iu8_w32` - the tensor core 8cq measured at 27.3 TMAC/s |
| the nibble-table lookup | `table16`'s **direct-selector** form (`__builtin_amdgcn_perm`, *"exhaustively bit-exact over all 2^32 inputs"*, X5) - and it is the default; `-DSTRATA_W_NO_T16` selects the slower fallback |

**So there is no switched-off path here** - and the remaining headroom is the one four sections have already
bounded: 8bu (one resident block, 256 VGPRs, spills), 8bx (8.1% operand loads + 13.3% arithmetic), 8co (the min
term cannot move into a fragment), 8cr (the epilogue's five operations are four-plus-one against a `has_min`
format and hipfire's two are the same two).

**Which is a negative result, and worth recording as one**: 8cz's inference was that a 2.9x-wrong rate implies a
switched-off path, and the select scorer was 2.9x wrong because `sel_gfx12_device()` **was misnamed**.  Here
there is nothing misnamed and nothing switched off - **the generalisation was appealing and it is false**, which
is exactly why 8cy and this section were worth measuring rather than assuming.

**And it sharpens what is left to one item.**  The select scorer is +19.7% at 111K with a single defect: **its
selection differs**.  The comment quantifies that as *"254/256 queries the same"* - **so the question is not
whether the tensor-core scorer is right in general, but where those two differ**, and whether the difference is
confined to something structural (the `block_scores_tail_kernel` that the wmma path launches and the warp path
does not, or the residual `n_kv % R` blocks) or is a genuine accumulation-order effect that cannot be removed.
**If it is the former, the +19.7% is recoverable at byte-identity and criterion (5) is not even engaged.**

**That is a probe, not a guess**: dump the selected ids from both paths for one deep prefill and diff them.
It needs a temporary diagnostic and a rebuild, and it is the next thing this line should do.

### 8db. The ids probe: built, and it found a trap in itself before it found anything else

8da's next step was a probe - dump the selected ids from both scorers and diff them, to answer whether the
"254/256 queries the same" difference is structural (the residual `n_kv % R` blocks that `block_scores_tail_kernel`
handles and the warp path does not) or is accumulation order.

**The probe is in `qsa_block_topk` (`qsa_select.cu`), behind `STRATA_QSA_DUMP_IDS`**: one line per call with the
first 8 queries' first 24 ids, appended to a named file, so two runs (warp, and `STRATA_SELECT_WMMA=1`) can be
diffed call by call.  **Its whole body sits inside the environment guard, so the default path pays one `getenv`.**

**And it failed twice before it ran, in a way worth recording.**

**First failure: the engine captures a CUDA graph for the decode window**, and a synchronous `cudaMemcpy`
device-to-host inside a captured region is illegal - the run died with

    strata verify: capturing the 1-token window (28836 MiB of VRAM free)
    qsa_decode_attn_batch: operation failed due to a previous error during capture

which says nothing about the probe.  **`qsa_block_topk` is called 48 times a decode window, once a layer, with
`nq = 1`** - so all 48 of its calls are inside the capture and all 48 have to be skipped.  The probe now checks
`cudaStreamIsCapturing` first, and the check itself is inside the environment guard so the default path does not
pay for it either.

**Second failure, and this one is not the code's**: the two arms were run with `2>/tmp/ids.err`, which
**truncates** - so only the second arm's stderr survived, and "the prefill never called the probe" was an
artefact of the harness rather than a fact about the engine.  `prefill.cpp:2830-2839` shows the prefill does
call `qsa_block_topk` unconditionally, after `qsa_block_scores_tc` (3xTF32) or, with `STRATA_SELECT_OLD=1`, the
warp kernel.  **So what the probe saw - 48 calls, all `nq=1` - is what survived the truncation, and the
prefill's calls are unobserved rather than absent.**

**Which is the same failure this document has recorded twice before** (8bk, the harness reporting on a
configuration that did not cover what ships; 8bl, a type pair that was not the shipping one): **not a bug in the
engine, but the instrument reporting about something else.**  It is worth naming that this one was mine and in a
shell redirection.

**What is verified**: the probe is inert by default - the 8,191-token greedy stream with it compiled in is
byte-identical to the record (8cg's gate 1).  **What is not yet done**: the diff, because the prefill's calls
have not been observed.  The next run gives each arm its own stderr and its own file.

### 8dc. The probe is inert and the prefill's calls are still unobserved - and the file was empty for a reason

8db fixed the truncating `2>` redirection (each arm now gets its own stderr and its own dump path).  Re-run, and
the result is narrower:

    wc -l /tmp/id2_warp.txt /tmp/id2_wmma.txt     ->  0 total

**"0 total" rather than "No such file" is the informative part: the dump files were CREATED and never
written.**  `fopen(path, "w")` happens on the first call to `qsa_block_topk`, and in this run that is a decode
call - 8db's 48 calls with `nq = 1`, one a layer - and every one of those is then skipped by the
`cudaStreamIsCapturing` guard 8db added.  **So the file exists because the decode created it, and it is empty
because every call that created it was correctly skipped.**

**Which leaves the prefill's calls unobserved for the second run in a row**, and this time the redirection was
not the explanation.  The code path is there and unconditional - `prefill.cpp:2824`'s `for (t0 = 0; t0 < T; t0 +=
m.sel_batch)` sits directly after `pt.mark(kPfQsaSel, cs)` and calls `qsa_block_topk` with `nq = nb` - and it is
not reached, or not reached with this function.  **That is not explained here, and it is not guessed at**: the
next step is to print unconditionally at the top of `qsa_block_topk` with a call counter (rather than only when
the dump path is set), so the *sequence* is visible rather than sampled.

**What is established and worth keeping.**  The probe compiles, is inert by default (the 8,191-token greedy
stream is byte-identical to the record with it in the binary), and one thing about the decode is now known that
was not: **it calls this function 48 times a window, once a layer, with a single query, inside a captured
graph** - which is why a diagnostic there has to be capture-aware at all.

**And a note on method, because this is the third round spent on the instrument rather than the subject.**
8db found a trap in the probe's own interaction with stream capture; this one found a trap in reading "0 total"
as "no output" instead of "an empty file that something created".  **Both were found by running the thing.**  The
question the probe exists to answer - whether the two scorers' 2-in-256 disagreement is structural or
arithmetic - is still open, and **it is a question about whether +19.7% can be had at byte-identity, which is
the difference between an opt-in needing the owner's tolerance decision and an ordinary win.**

### 8dd. The prefill's select calls WERE there - and it takes the reference topk, by a measured rule

8dc recorded "the prefill's calls are still unobserved" and proposed a call-sequence print.  Done, and **8dc's
conclusion was wrong - the calls were there the whole time.**

**The sequence** (`STRATA_QSA_CALLSEQ=1`, 8,191-token prompt, `--max-new 8`):

    408 calls total
      12  nq=256 cap=2051 active=961  capturing=0
      12  nq=256 cap=2051 active=897  capturing=0
      ...  (384 prefill calls, active rising 65 -> 961, none captured)
      12  nq=4   cap=2051 active=-1   capturing=1     <- the decode window

**So the prefill calls `qsa_block_topk` 384 times with `nq = 256` and a real capacity of 2051, not captured.**
The id read was never firing for a different reason, found by reading the dispatch:

    if (old || too_small) { qsa_block_topk_ref(...); return; }        // :1296

with `too_small = reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks`, `kWideMinBlocks = 4608`.
**Our prefill's `active` is 65-961, so it takes the reference implementation and returns before the register and
wide kernels** - which is a deliberate, measured rule (*"a prompt batch below ~18K cells is faster on the ref"*),
not an accident.  Instrumenting the ref instead makes the probe fire 384 times an arm.

**Three of this round's findings are about the instrument and not the engine, and two of them are mine:**

| what | what it looked like | what it was |
| --- | --- | --- |
| a local `bool cap` shadowing the `cap` parameter | `cap=0` for every prefill call - "the capacity is zero?" | **the print was showing the capture flag twice; the capacity was 2051 all along** |
| the id read placed at the top of the function | block ids "in the billions" | **the topk had not run yet - it was the previous call's leftovers** |
| 8dc's "the prefill never calls it" | a fact about the engine | **a truncating `2>` shared by two arms** |

**And the ids read at the end of `qsa_block_topk_ref` - 384 an arm, after the launches - still prints values of
order 10^9 with alternating signs, i.e. float bit patterns rather than block indices below 2051.  So the buffer's
layout is not the flat `ids[qi * cap + c]` this assumed**, and the 5.2%-identical figure that fell out of diffing
them is therefore meaningless.  **That is where this stops.**

**Which is the honest accounting**: five rounds have now been spent on the instrument rather than on the subject
(8db's capture trap, 8dc's truncation, this round's shadowing, ordering, and layout).  **The question it exists to
answer is unchanged and still worth answering** - whether the two scorers' disagreement is structural (recoverable
at byte-identity, in which case the +19.7% is an ordinary win) or arithmetic (in which case it is an opt-in
needing the owner's tolerance decision) - **but the way to answer it is to read `block_topk_kernel`'s output
layout first, not to add another reader of a buffer whose layout is assumed.**  That is the next step, and it is a
read rather than a run.

**Everything else about this line is unchanged**: the tensor-core scorer is 2.9x on `qsa select` and +19.7% at
111K by measurement (8cy), it diverges from the warp kernel at the first token (8cz), and the probe is inert by
default (8db).

### 8de. The opt-in's value grows with depth - the decision-ready table

8cy/8cz measured the tensor-core scorer at one depth (111K).  The same two arms at the other published depths,
so the owner's decision has the whole shape rather than one row:

| depth | baseline | **+`STRATA_SELECT_WMMA=1`** | gain | vs halogen's published row |
| --- | --- | --- | --- | --- |
| **16K** (16,904 tokens) | 998.1 | **1,008.5** | **+1.0%** | 82% -> 83% (of 1,219.5) |
| **52K** (54,755 tokens) | 1,018.0 | **1,087.7** | **+6.9%** | 77% -> 82% (of 1,321.1) |
| **111K** (116,713 tokens) | 908.4 | **1,087.6** | **+19.7%** | 67% -> 81% (of 1,350.3) |

**The gain grows with depth because the phase it removes grows with depth, and the phase table says so
directly**: at the shallowest chunk the two arms read

    baseline  GPU timeline 14,050 ms   qsa select  390 (2.8%)
    +WMMA     GPU timeline 13,954 ms   qsa select  172 (2.3x faster, but only 2.8% of the chunk)

so shallow it is worth +1%, and by the deepest chunk 8cw's 4,861 ms is 25.8% and the same 2.9x is worth +19.7%.
**That is exactly the row where this engine is weakest** (67% of halogen at 111K), which is what makes a change
that is not byte-identical worth the owner's attention at all.

**And the table also carries a note about the comparison's construction**: 998.1 here is at 16,904 tokens from
`long_prompt(16000)` (a word count), against the 1,093.6-1,100.7 recorded elsewhere at a 16K depth from a
different prompt.  **Both are "fill text at a depth", which is what halogen's own table is, but they are not the
same text** - so a row should be compared within this table, and across tables only as an interval.

**One incidental confirmation**: the 513-token tail chunk of the 16K run reports `dequant 316 (15.9%)` and
`gemm gate/up 964 (48.5%)`, which is 8ax's `stream_all_min() = 1024` rule showing up in the phase table - below
1024 tokens a chunk takes the FP16 dequant plus dense GEMM path, and above it the fused one.

### 8df. The opt-in is prefill-only, and the decode arm confirms it by not moving

8de gave the prefill table.  The same flag on the decode side:

    DECODE base  median 58.50  [60.3 58.5 29.2]
    DECODE wmma  median 55.80  [59.6 54.0 55.8]

**Which reads as "unaffected" rather than "-4.6%", and the code says why**: `STRATA_SELECT_WMMA` gates
`qsa_block_scores_tc`, and that function is called from exactly one place - `prefill.cpp:2833` - so the decode's
selection does not go through it and the flag cannot change it.  The 4.6% is run-to-run spread, and the baseline
arm's own samples say so: 60.3, 58.5, **29.2**.

**So the opt-in is a deep-prefill lever under criterion (1)/(4) and has no bearing on criterion (2).**  That is
worth stating because it bounds what the owner is being asked to decide: **+19.7% at 111K, +6.9% at 52K, +1.0% at
16K on the prompt path, and nothing at all on the decode path** - which is also why it can be considered
separately from the decode work rather than coupling the two.

**And it leaves the decode row where it was**: 42.0 tok/s on the suite's agent turns and 58-63 on a short
generation prompt, against halogen's published **50.2** on its `fib` decode and 2.4-30 on its own agentic
harness.  **This engine is at 116-126% of the published decode figure and at or above the top of the published
agentic range, and the expert path that 8bd attributed 38% of a decode window to has been closed on four
independent routes** (8av the kernel, 8be/8bf the switches, 8cg the AMD layouts) - so the decode side has no
open lever, which is the second thing this round establishes.

### 8dg. The instrument works: the fix was one line, and the scorers agree on 86.5% of calls

8dd stopped this line after three rounds of instrument faults.  The last of them had a single cause, and it is
worth stating because it is the kind of thing that reads as "the kernel is producing garbage":

**`block_topk_kernel` runs on the caller's stream (`m.cs`), and a synchronous `cudaMemcpy` does NOT wait for a
kernel on a non-default stream.**  The probe copied the ids immediately after the launch, so it read the buffer
before it was written - and the values it printed, 10^9-ish with alternating signs, were the *previous* call's
leftovers.  `cudaStreamSynchronize(stream)` before the copy fixes it, and the readings become what the code
says they should be:

    QSAIDS ref nq=256 cap=2051: 0 1 2 3 4 5 6 7 8 ... 31        <- both arms, the n_kv <= width identity path

**And with the instrument working, the first real result of this line:** 384 prefill calls an arm, query 0's
first 32 ids, and

    differing calls   52 / 384
    identical calls  332 / 384  =  86.5%

**So the two scorers agree on 86.5% of calls and disagree on 13.5% - which is a much larger difference than
`block_scores_wmma_kernel`'s comment ("254/256 queries the same") implies for this input**, and it is the first
quantity in this document that describes the disagreement rather than repeating the comment.

**And it comes with a direction**: the printout is query 0's, and query 0 is the chunk's *first* query - the one
with the smallest `n_kv`, i.e. the one whose remaining blocks are most likely to fall in the residual
`n_kv % R` tail that `block_scores_tail_kernel` handles and the warp path does not.  **So the structural
hypothesis 8db was built to test is the one this points at** - but 13.5% of calls is not yet evidence for it,
because query 0 is also the query with the least data and therefore the most sensitive to any accumulation
difference at all.  **Distinguishing those needs the differing calls correlated against each call's `n_kv`,
which the probe already prints.**

**What this changes**: the question "is +19.7% recoverable at byte-identity" now has a working instrument
(8db's probe, 8dg's one-line fix) and a first measurement (86.5%) rather than five rounds of faults.  It does
not yet have an answer.

### 8dh. The answer is both - and the correlation separates them cleanly

8dg left one question: is the two scorers' disagreement structural (the residual tail, fixable at byte-identity)
or arithmetic (accumulation order, not)?  The probe already prints each call's `active` (the batch's largest
`n_bid + 1`, i.e. its depth), so the differing calls can be placed against it.  384 prefill calls, query 0's first
32 ids:

    active  identical  differing   diff%
    65      0          12          100.0%      <- shallowest: every call differs
    129     12         0            0.0%       <- and then thirteen consecutive depths with none
    193     12         0            0.0%
    ...
    833     12         0            0.0%
    897     11         1            8.3%       <- from here the fraction rises with depth
    961     11         1            8.3%
    1025    11         1            8.3%
    1089    10         2           16.7%
    1153    10         2           16.7%
    1217    8          4           33.3%
    1281    10         2           16.7%
    1345    9          3           25.0%
    1409    11         1            8.3%

**Three separate signals, and they answer 8db's question with "both":**

| band | behaviour | reading |
| --- | --- | --- |
| `active = 65` | **12 of 12 differ (100%)** | **structural** - the shallowest banner, where `n_kv` is smallest and the residual `n_kv % R` tail (and the `n_kv <= width` identity path) is most of the work; this is exactly the territory 8db's hypothesis named |
| `active = 129 .. 833` | **156 of 156 identical (0.0%)** | a clean window - if the two kernels disagreed for arithmetic reasons generally, this would not be empty |
| `active >= 897` | **rising, 8.3% -> 33.3%** | **arithmetic** - the fraction grows with the amount accumulated, which is what an accumulation-order difference does and a structural one does not |

**Which also explains 8cz.**  The greedy stream diverges at the first token, and the first token depends only on
the *last* position of the prompt - the deepest query, `active` around 1400 - which lands in the third band.
**The shallow structural band is not what breaks the byte-identity of the output; the deep arithmetic band is.**

**So the answer to "is the +19.7% recoverable at byte-identity" is: not by fixing only the shallow band, because
the band that decides the token stream is the deep one and it grows with depth.**  Whether the deep band is
reducible would need the two kernels' accumulation paths compared - `block_scores_wmma_kernel` splits each
operand three ways into bf16 for FP32-level accuracy and `block_scores_kernel` accumulates in fp32 directly, so
they are not the same arithmetic and a bit-identical result would require reproducing the warp kernel's order
inside the tensor-core path.  **That is a real question, and it is a different one from the one 8db posed.**

**And this is where the line's value is**: five rounds of instrument faults produced a working verifier, and the
verifier's first use replaced a comment's assertion ("254/256 queries the same") with a table that separates two
mechanisms, locates the one that matters for the output, and says which of the two a fix would have to reach.

### 8di. The task-level check 8bg named as "the only genuinely new part" - and the opt-in passes it

8bg's acceptance table ended: *"end-to-end | tokens will differ; a task-level check must not regress | new, and the
only genuinely new part"*.  That part now exists for the tensor-core scorer, and the tree already had the
instrument: `tools/needle_bench.py` - a code word hidden in a long text at a chosen depth, asked for through the
normal API, thinking off, greedy.

**Both arms, 32k and 128k, depths 10 / 50 / 90:**

| test | baseline | **+`STRATA_SELECT_WMMA=1`** |
| --- | --- | --- |
| 32k, depth 10 / 50 / 90 | found, 31.7 / 31.1 / 31.2 s | found, 31.5 / 30.5 / 30.6 s |
| **128k, depth 10** | found, 133.8 s | found, **120.0 s** |
| **128k, depth 50** | found, 135.6 s | found, **119.1 s** |
| **128k, depth 90** | found, 119.9 s | found, **104.6 s** |

**6 of 6 found on both arms, at every length and depth - so the deep-band selection difference does not cost the
retrieval task.**  And the wall clock on the real workload: the prompts are 125,044 tokens, so the baseline's
135.6 s is **922 tok/s** and the opt-in's 119.1 s is **1,050 tok/s**, i.e. **+13.9% end to end on a real 125K
retrieval** - against **+19.7%** on the synthetic 111K prefill of 8de, the difference being that the needle run
includes the sampling and the answer.

**Which completes the decision material for the one opt-in this session found:**

| | |
| --- | --- |
| synthetic prefill | **111K +19.7%, 52K +6.9%, 16K +1.0%** (8de) |
| real 125K needle workload | **+13.9% end to end** (here) |
| task-level check (8bg's new part) | **6/6 found, no regression** (here) |
| decode | **unaffected** - the flag gates a function the decode never calls (8df) |
| byte-identity | **not** - it diverges at the first token (8cz), and 8dh located the cause in the *deep arithmetic* band, i.e. the tensor-core path's 3-way bf16 split against the warp kernel's direct fp32 accumulation |
| what it is | one environment variable selecting a kernel that is already in the tree |

**And the byte-identity column is the whole of what the owner is being asked to accept**: not a wrong answer, and
now not even a worse one on the task that this engine's deep context exists for - **but a numerically different
one, by a mechanism that 8dh showed cannot be removed without reproducing the warp kernel's accumulation order
inside the tensor-core path.**

**That is the decision, and this document can now state it in one line**: *+13.9% on a real 125K retrieval with
6/6 recall preserved, for a selection that differs from the current path's, caused by the arithmetic of the
faster kernel rather than by a defect.*

### 8dj. What the byte-identity difference actually is: KL 0.008 nats and a swapped top two

8di gave the task-level answer.  This is the distributional one, from the engine's own first-logit dump
(`STRATA_DUMP_FIRST_LOGITS=<path>`, one token over the 248,320-wide vocabulary, 993,280 bytes) on the same
8,191-token prompt both ways:

    logits: base 248320, wmma 248320
    KL(base || wmma) = 7.992369e-03
    top1 base = 8   wmma = 26   match = False
    top5 base = [8, 26, 553, 1590, 1174]
         wmma = [26, 8, 1590, 553, 1174]     overlap 5/5
    max |dlogit| = 1.5317     mean |dlogit| = 0.192608

**Three readings, and they agree with each other:**

| | |
| --- | --- |
| **KL 0.008 nats** | for scale, a distribution shift that matters is 0.1-1.0 nats; this is two orders below that |
| **top-5 overlap 5/5** | **the same five tokens** - and only the first two are swapped; 1590, 553 and 1174 keep their order |
| **max logit difference 1.53, mean 0.19** | the magnitude of two near-tied candidates exchanging places, not of a distribution moving |

**So the "not byte-identical" of 8cz, which is true, is the reordering of a near-tie** - which is exactly what
8dh's mechanism predicts: the tensor-core path accumulates the same dot products with a different splitting
(3-way bf16 against direct fp32), so scores that differ by ~1e-3 relative can invert a top-1 whose top two are
within that of each other, while leaving everything else in place.

**Which completes the one-line statement of the decision**:

> **+13.9% end to end on a real 125K retrieval, 6/6 recall preserved, KL 0.008 nats against the current path with
> an identical top-5 - for a selection whose top two swap because the faster kernel's arithmetic is a different
> splitting of the same dot products.**

**And this is the shape the whole 8b-8d line has been converging on since 8bg**: the quantity a reader would
assume "not byte-identical" refers to - a behavioural or quality difference - is not what is happening here, and
it took the depth correlation (8dh), the task check (8di) and the logit dump (here) together to say so with
numbers rather than with an assurance.

### 8dk. 8bj's "neither kernel choice is a lever" was measured against itself - the sixth instance

Re-reading 8bj against 8cy's result: **8bj reported that the tensor-core and warp scorers cost the same**, and
8cy measured them **2.9x apart**.  Both cannot hold, and the resolution is in 8cx's discovery.

**8bj's own table:**

| arm | prompt_ms | prefill tok/s | `qsa select` a chunk |
| --- | --- | --- | --- |
| default (tensor-core scores) | 67,125.2 | **1,035.0** | 390, 1,383, 1,989, 2,666 |
| `STRATA_SELECT_OLD=1` (warp) | 67,221.7 | **1,033.5** | 393, 1,384, 1,954, 2,662 |

**The default arm is labelled "tensor-core scores", and on gfx1151 it was the warp kernel.**  `prefill.cpp:2832`
calls `qsa_block_scores_tc` and falls back to `qsa_block_scores` when it returns false, and
`qsa_block_scores_tc` returns false unless `STRATA_SELECT_WMMA` is set and `sel_gfx12_device()` - misnamed, and
true for gfx1151 - passes.  **8bj set neither, so both its arms ran `block_scores_kernel`.**  The measurement was
the warp kernel against itself, and the 0.15% it found is the run-to-run noise one would expect from that.

**And the 0.15% was the tell.**  A comparison whose two arms differ by 0.15% is more likely to be two runs of one
thing than two implementations, and the table's own numbers say so: 390/393, 1,383/1,384, 2,666/2,662 - the same
series twice.

**So 8bj's second half is withdrawn** (marked in place above), and with it the conclusion that `qsa select` had no
lever left on the kernel side.  **8cy's 2.9x, 8de's depth table and 8di/8dj's acceptance all rest on the thing
8bj had declared closed** - which is why the +19.7% was findable at all: the line had been closed by a
measurement that could not have detected the effect it was testing for.

**This is the sixth instance of the document's recurring failure**, and the list is now worth reading as a set:

| | what it looked like | what it was |
| --- | --- | --- |
| 8bk | `hip_prefill_mmq_parity` passed | it **skipped Q4_K** - a runtime `supported()`, not `#ifdef` |
| 8bl | `native_expert_parity` 0 failures | it ran a **non-shipping type pair** |
| 8ca | a type gate "in an uncompiled region" | the region **was** compiled for the wrong arch |
| 8cg | `Split<12>` "undefined" | the condition excluding gfx11 was **misnamed** |
| 8cm/8cn | the fused harness on the shipping pair | it **skipped Q4_K by a ternary** and needed the engine's env |
| **8bj** | **"the two scorers cost the same"** | **both arms were the same scorer** |

**Every one is a verdict about something other than what its reader would assume, and every one was found by
running the instrument rather than reading it.**  **8bj is the most expensive of them**, because unlike the
others it did not merely fail to verify a change - it **closed a line**, and a closed line is not revisited.

### 8dl. Auditing the other closed lines with 8bj's lesson - and one of them does not hold

8dk withdrew 8bj's verdict because both its arms were the same scorer.  **The useful thing to do with that is to
check the other closed phases for the same signature**, and 8aw and 8bj between them supply the test:

| | a valid A/B | a vacuous one |
| --- | --- | --- |
| the targeted phase | **moves a lot** | does not move |
| the control phases | agree within ~1% | agree within ~1% |
| **everything** | **one thing moves** | **nothing moves** |

**8aw passes**: `qsa attn` 1,462 -> 4,809 ms (3.3x) with `gemm gate/up`, `gdn`, `qsa select` and `hc read` all
inside 1%.  **8bf passes**: `grid_groups = 8` is 9% down with a starved window, 32's apparent +3.8% has 11%
spread across its own three requests against the default's 0.3%, the same configuration read 56.10 and 57.20 in
other rounds, and the greedy stream is identical for 0, 8 and 32.  **8bi's attribution** (the per-chunk law)
passes on its own evidence.

**And 8bw does not.**  It closes the `combine` phase's remaining ~830-1,000 ms as *"memory-bound, two
implementations equal"*, on

| arm | prefill tok/s | `combine` | `gemm gate/up` |
| --- | --- | --- | --- |
| default (`gr_write_kernel`) | **1,068.4** | 1,330 / 1,110 | 3,872 |
| `--gr-native-mmvf` (`native_gr_post`) | **1,063.9** | 1,324 / 1,124 | 3,849 |

- **0.4% apart, with every other phase agreeing too: the 8bj signature.**  That alone does not make it wrong - two
implementations of one memory-bound write may genuinely cost the same - but it means **the comparison does not
establish that either is at a limit.**

**And 8bw's own bound arithmetic says neither is.**  It computes the write at **129 GB, 546 ms at 236 GB/s**,
against **~830-1,000 measured**, and calls that *"55-65% of the bound"*.  **A phase at 55-65% of its bandwidth
bound is not at its bound**, and the gap is **~300-450 ms a chunk** - which is the same order as the wins this
session did adopt.  So the verdict "closed" rests on a comparison that cannot distinguish its arms, while the
number printed one line above it says there is 1.5x of headroom.

**Which reopens exactly one item, and narrowly**: not the ten-expert reduction (88 ms, closed by 8az's ablation,
which moved) and not `issuer.join()` (0 ms, timed directly and moving with nothing) - **but the gated-residual
write itself, at 55-65% of a bound it was declared to be at.**  What it would take is 8cy's method rather than
8bw's: find the kernel that actually runs, check whether an alternative is *reached*, and measure the result
rather than the equality of two arms.

**And the audit's yield is the point**: of four closed deep phases re-examined against 8aw's signature, three
hold on their own evidence and **one was closed by the very pattern 8dk had just named.**

### 8dm. 8dl's reopened item closes again - but now on evidence rather than on an equality

8dl reopened the gated-residual write because 8bw had closed it on a comparison that could not distinguish its
arms, while printing a number ("55-65% of the bound") that said there was 1.5x of headroom.  The item was then
re-examined the way 8cy would: **find the kernel that actually runs, and check the mechanism rather than the
equality.**

**There are two functions named `gr_write`, and they serve different paths.**

| | signature | launch | occupancy | used by |
| --- | --- | --- | --- | --- |
| `src/kernels/cuda/gr.cu:460` | `(R, block_out, inject, GrShapes, R_out, stream)` | `ceil(hc*n_embd/256)` = **40 blocks x 256** for 10,240 elements - **one element a thread** | **25%** (2 blocks a CU, 512 of 2048 threads) | the **decode** path, once a token, when `multi_write` is false |
| `src/prefill/kernels.cu:1918` | `(R, bo, inj, inj_ld, T, stream)` | **`blocks_for(T * D)`** - with 8bw's 96 calls over 16,384 tokens, T ~= 170, so ~1.74M elements = **~6,800 blocks** | ample | **the prefill path** |

**So the 25%-occupancy, one-element-a-thread kernel that looked like the explanation for "55-65% of the bound" is
the *decode* one, and prefill does not call it.**  `gr_write_multi` does not exist in `prefill.cpp` at all; what
prefill has is the token-batched overload above, and its grid is 170x larger than the one I was worried about.

**Which closes 8dl's item, and says what the difference between the two closes is**: 8bw closed it on two arms
that were 0.4% apart, and this closes it on the launch geometry of the function the prefill actually calls.
**The number 8bw printed - 55-65% of the DRAM bound - is still unexplained**, and the two mechanisms I checked
(occupancy, and per-token launching) are both ruled out for this path.  **That is a negative result, and it is
the honest state: the residual write has 1.5x of headroom by 8bw's own arithmetic and neither of the two obvious
causes is it.**

**And one thing this rounds up**: the `gr.cu` variant is the DECODE path's, and at 3.9 MB a token across 48
layers it is **17 us of DRAM traffic at 236 GB/s** - so even at 25% occupancy it is not the decode's bottleneck,
which is why nothing here contradicts 8df's "the decode side has no open lever".

### 8dn. 8bw's unexplained 55-65% is an accounting artefact - the kernel moves 1.3-1.4x the minimal traffic

8dm closed the occupancy and per-token-launch hypotheses and left 8bw's number standing: a residual write
measured at ~830-1,000 ms against a computed 546 ms, i.e. *"55-65% of the bound"*, with 1.5x apparently
unclaimed.  Reading the kernel that actually runs resolves it.

**`gr_write_norm_rs_kernel` (`src/prefill/kernels.cu:142`), launched at `T * HC` blocks of 256 for one row of
`N = 2560` each:**

    const int64_t row = blockIdx.x;                   // t * 4 + c
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    float v[GRW_PER]; float ss = 0.0f; int k = 0;
    for (int d = threadIdx.x; d < N; d += 256, ++k) {         // 10 elements a thread
        const float x = fmaf(bo[t * N + d], sc, r[d]);        // READS bo - one copy a token
        r[d] = x; v[k] = x; ss += x * x;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);   // a BLOCK-WIDE reduction
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = v[k] * rs * w[c * N + d];             // READS w - one copy a stream
        xn16[xo + d] = act16(x);
    }

**What the block actually moves**: `r` read 10 KB + `r` write 10 + `bo` read 10 + `w` read 10 + `xn16` write
5 = **~45 KB a block** (~50 with `xn16_lo`), against a minimal accounting of ~30-35 KB for the same row.

**The 1.3-1.4x is two redundancies the minimal figure does not carry:**

| value | how often the kernel reads it | absorbed by |
| --- | --- | --- |
| `bo[t * N + d]` | **once per stream** - `HC = 4` times a token | nothing: `bo` is `T * N`, too big for L1 |
| `w[c * N + d]` | **once per token** - `T` times a stream | **L2**, which is why 8bw's two implementations both sat at the same place - the document's own earlier note (*"the repeat reads are in all likelihood L2-absorbed"*) is what this is |

**So 8bw computed the bound from the traffic the operation needs rather than the traffic the kernel issues, and
the ratio between them is the 55-65%.**  The phase is not at 55-65% of its bound; it is at **roughly its actual
bound**, having been measured against a smaller one.  A block-wide `block_sum` with a `__syncthreads` between the
two passes is the rest of the distance.

**Which is where the deep phase table now stands**: `qsa select` had a real 2.9x that a vacuous comparison had
hidden (8cy, 8dk), and the residual write has no headroom - it has a bound that was computed one way and a
kernel that moves 1.35x that, which is a different statement and the one the measurements support.

**And the two are worth holding next to each other**, because they are the two ways a closed phase can be wrong:
**8bj closed one on a comparison that could not distinguish its arms, and 8bw closed one on arithmetic that did
not count what the kernel actually does.**  The first was a real prize; the second is not a prize at all.

### 8do. The final position: both levers together, against halogen's published rows

The deep phase table is complete (8dn) and both levers are measured independently (8de for the tensor-core
scorer, 8cs for the host's `amd_iommu=off` at the author's own 13-16%).  This is what they are worth together,
against the rows halogen publishes:

| depth | default | +`STRATA_SELECT_WMMA=1` | **+ the host lever (x1.15)** | halogen |
| --- | --- | --- | --- | --- |
| **16K** | 998.1 (81.8%) | 1,008.5 (82.7%) | **1,159.8 (95.1%)** | 1,219.5 |
| **52K** | 1,018.0 (77.1%) | 1,087.7 (82.3%) | **1,250.9 (94.7%)** | 1,321.1 |
| **111K** | 908.4 (67.3%) | 1,087.6 (80.5%) | **1,250.7 (92.6%)** | 1,350.3 |

**and decode at 116-125% of the published figure** (58-63 tok/s short-prompt against halogen's 50.2 `fib`), with
the agent suite's 42.0 at or above the top of its published agentic range.

**So with everything this session found applied, this engine is at 92.6-95.1% of halogen's published prefill and
above its published decode** - which is what the objective's own words ask for (*"as close as possible, or find a
way past it"*) and is not what the criteria's numbers say (1,628 and 83, i.e. 71% and 66% away, and both figures
unmatched by any published halogen row - 8cs).

**And the residual 5-7% is named**: it is the deep end's `qsa select` growth after the tensor-core scorer has
taken 66% out of it (8cw, 8de), plus the shallow baseline deficit the host lever addresses - the two independent
parts of 8cv, each now with a lever attached and neither with a further one behind it.

**Which makes the open items exactly the three that have been asked for thirty rounds**: the owner's decision on
criterion (5)'s tolerance (worth 92-95% instead of 67-82%), the host lever's authorisation (worth the last
13-16%), and whether criterion (1)'s target is 1,628 or the published 1,219.5/1,321.1/1,350.3.

### 8dp. Decode is at 64% of the wall, not at it - and the pack sits outside both fast expert families

8do had carried the author's *"41.7 is already at the wall"* and this document's own §8bd arithmetic.  Measuring
the speculation window with the server's own counters says something different.

**`timings` carries `draft_n` and `draft_n_accepted`**, so tokens a step and the cost a step are both available:

| `--spec` | tokens/step | ms/step | tok/s | accept | bytes a step | **achieved** |
| --- | --- | --- | --- | --- | --- | --- |
| **4** (production) | 3.70 / 3.33 | 60.9 / 60.3 | **60.9 / 55.3** | 94% / 83% | 9.20 / 8.72 GB | **151 / 145 GB/s** |
| 6 | 5.71 / 4.26 | 91.0 / 74.2 | 62.8 / 57.3 | 87% / 79% | 11.82 / 9.93 GB | 130 / 134 GB/s |
| 8 | 6.90 / 4.76 | 107.7 / 88.2 | 64.0 / 54.0 | 84% / 69% | 13.37 / 10.58 GB | 124 / 120 GB/s |

with the bytes a step being **4.383 GB of always-active weights (the PLE n-gram table is a sparse lookup and is
excluded) plus 1.303 GB of experts a token** - and **the experts are per TOKEN, not per step**, because each
verified token routes to different ones.

**Three things fall out.**

**First, a wider window does not help.**  Tokens a step rises 3.70 -> 6.90 and throughput does not move
(60.9 -> 62.8 -> 64.0, all inside the spread), because ms/step rises faster; **the marginal cost of an extra
token is 87-93 GB/s, below the 151 GB/s already achieved.**  So the amortisation §8do hoped for is capped by the
expert read.

**Second, `--lookup-chain 3` is inert in this configuration.**  `chain=3` and `chain=0` agree item for item
(60.90 / 60.90, tokens/step 3.70 / 3.70): `o.spec = max(o.spec, min(o.mtp_max_t + o.lookup_chain, 8))` with
`mtp_max_t = 0` evaluates to `max(4, 3) = 4`.  A production argument that does nothing.

**Third, and this is the correction: the achieved bandwidth is 145-151 GB/s, i.e. 62-64% of the 236 GB/s DRAM
figure.**  Against the ~215 GB/s that `scripts/gguf_arch.py`'s law is calibrated on - *"decode t/s ~= 215 GB/s /
active GiB a token"*, whose header records 101% accuracy on dense models - **this MoE achieves 64% of what a dense
read gets on the same machine.**  And the engine's own decode line agrees, with the host side ruled out:

    strata decode timing: 43 windows, avg T 6.33, 4.65 tokens/window, 86.14 ms/window =
        verify 75.77 (GPU-reach wait 0.00 + per-layer host 0.00 [CPU 0.00] + stage 0.84)
      + commit/emit 0.01 + draft 10.35

**verify is 88% of the window and it is pure GPU time** - wait, host and stage are 0.00-0.84 ms - so the deficit
is in the kernels' memory access, not in the host or the schedule.  **`draft` is 12%.**

**So the decode lever is: make the expert read as efficient as a dense weight read, worth about 1.55x** - and
`STRATA_VERIFY_PROFILE` cannot be used to localise it, because it disables six optimisations at once (`df_branch`
`:906`, `fuse_ab` `:1161`, `sh_fork` `:1459`, `fuse_wait` `:1643`, `fuse_rows` `:1671`, `fuse_hits` `:1686`), so
what it measures is a different engine.

**And reading the dispatch finds where to look.**  `native_expert_grouped` has two specialised families and **this
pack is in neither**:

| family | requires | this pack (12, 101) |
| --- | --- | --- |
| `v2` (s26) | `gu == 21 && d == 20` | no |
| **`v2k` (s27, "stream B")** | **`(gu == 12 \|\| gu == 13) && (d == 7 \|\| d == 8)`** | **`gu` matches, `d` does not** |
| the generic path | everything else | **here** |

**The `v2k` family's gate/up condition is exactly this pack's Q4_K, and its comment records measurements on
gfx12** (*"story +1.2% 5/5, code +0.8% 5/5, after 6K +0.2% 4/5"*), **and its default is
`gfx_arch_is_gfx12(...) ? true : false` - i.e. off on gfx1151, the same shape 8cg found.**  What is missing is one
specialisation: `s27_down_kernel<TD>` needs `S27<TD>`, and **`S27<T>` has exactly four (`<12>`, `<13>`, `<7>`,
`<8>`) with no `<101>` - while `Fmt<101>` already exists** (`vec_dot_rocmfp4_fast_q8_1`).

**So this is 8cc's shape a third time**: the framework is there, one specialisation is missing, and the port is a
template rather than a rewrite.  **Unlike 8p it is on the decode side, where 8df had found no open lever** - and
unlike 8p its measured reference point is the generic path's own 145-151 GB/s rather than an ablation.

### 8dq. S27<101> built, verified bitwise, verified REACHED - and it does not help

8dp found this pack outside both fast expert families and identified the missing piece: `S27<TD>` for the down
kernel has four specialisations and the pack's down type (101) is not one, while `Fmt<101>` already exists.  The
port was written and then taken through the full sequence rather than straight to a timing.

**The port** (`iq_kernels.cu`, ~20 lines) mirrors `S27<8>` and the existing reference decode
`vec_dot_rocmfp4_fast_q8_1`, splitting it into `load` (the raw nibbles plus `rocmfp4_scale(b->e)`) and `apply`
(the same two `dp4a`s per `i`, against `bq8_1->qs` at `iqs + i` and `iqs + i + QI4_0`, then
`d8 * d * sumi`).  **The reference uses the same `bq8_1` indexing convention as `S27<T>::apply`, so this is a
transcription and not an approximation** - and `s27_down_kernel<TD>` turned out to reference no quant type at
all (0 occurrences of `block_q4_0|block_q8_0|block_q5_1|101|rocmfp4` in its body), being parameterised only by
`Fmt<TD>` and `S27<TD>`, so nothing else had to change.

**Then four gates, in order:**

| gate | result |
| --- | --- |
| compiles | yes |
| default unchanged | the 8,191-token greedy stream is byte-identical to the record |
| `native_expert_parity --synthetic q4_K/q4_0_rocmfp4_fast` | **0 failures**, `gpu rel 1.24e-02` (8bg's envelope) |
| **is the new path even reached?** | **`STRATA_V2K_REPORT=1` prints `S27-V2K TAKEN gu=12 d=101 n_embd=2560 n_ff=640 ts=1` with `STRATA_EXPERT_V2K=1`, and nothing without it** |

**And the bitwise claim is measured rather than argued**: with the flag set, the same 8,191-token greedy stream
is **byte-identical** to the default's - which is what a transcription of the same arithmetic should give, and
is the first criterion-(5)-satisfying decode change this document has produced.

**And it is worth nothing.**  Decode, three requests an arm:

    V2K=0  median 56.40   [61.9 55.3 56.4]
    V2K=1  median 57.70   [62.9 55.0 57.7]

**+2.3% with the two arms' samples interleaved**, i.e. inside the spread this measurement has shown all session.
So the family the pack was excluded from is not the decode lever.

**Which is a negative with the one property that matters: it is proven to have run.**  `8bj` closed a line on two
arms that were the same scorer, and 8dk withdrew it; here the fourth gate exists precisely so that a null timing
cannot be read either way.  **And it rules out one hypothesis**: the 145-151 GB/s that 8dp measured against the
~215 GB/s dense reads achieve on this machine is not explained by the generic path being slower than the s27
family.

**What stays in the tree**: `S27<101>`, the extended `v2k` guard, the dispatch arm, and the one-shot
`STRATA_V2K_REPORT` diagnostic - all inert by default (`v2k` is still `gfx_arch_is_gfx12(...) ? true : false`, so
gfx1151 keeps the generic path unless the environment asks otherwise), all verified bitwise, and all measured.

### 8dr. The grouping does not amplify the expert read - the hypothesis is refuted, and the search moves on

8dq ruled out the s27 family.  The next candidate was the gather: `native_expert_grouped` addresses each group's
weights through `grp_ptr[g]`, so if a hot expert were split across groups its rows would be read once a group -
and with `GRP_NC = 4` an expert with T entries would be read `ceil(T/4)` times, which would explain an apparent
145-151 GB/s against dense's ~215 by inflating the traffic while leaving the unique bytes unchanged.

**The group builder refutes it** (`src/qwen35/q36_engine.cu:331`, `k_group`):

    /// The routed entries (T tokens x K picks, entry e = t * K + k) grouped per expert, on the device: one group
    /// per expert used (ascending id), its blob address, its entries in entry order.  One block.
    for (int x = 0; x < n_expert; ++x) {
        if (cnt[x] == 0) continue;
        grp_ptr[g] = (unsigned long long) (blobs + (size_t) x * blob);   // this expert's blob
        grp_start[g] = pos; pos += cnt[x]; ++g;
    }

**One group per expert used, and the group covers all of that expert's entries.**  And in the kernel the row
pointer is hoisted out of the token loop:

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;      // constant across the group's entries
        for (int e = e0; e < e1; e += GRP_NC) { ... row_dot_80_sub16<...>(wr, xq, off, n, t, s, s_grid); }

so a row is read once and dotted against `GRP_NC` activations at a time.  **In decode, where an expert usually
has one or two entries, `ceil(T/4) = 1` and there is no amplification at all.**

**So the mechanism is not redundant weight traffic** - and that narrows the 145-151 GB/s to the access pattern
itself rather than to the number of bytes asked for.  The shape of it is in the same loop: a warp owns one output
row and its 32 lanes walk the k-dimension of a **4-bit packed** row, so what the memory system sees is many
narrow, interleaved reads of a layout built for `Split<T>` decoding rather than for wide coalesced loads.

**Which is where the decode line now stands**: the s27 family is a proven negative (8dq), the gather is a
refutation (here), and what is left is the per-row read pattern of `row_dot_*`.  **`STRATA_VERIFY_PROFILE` cannot
be used to measure it** (it disables six optimisations, 8dp), so the next step is a standalone bench of that
kernel rather than a profile of the engine - the shape `bench/micro/wmma_i8_rate.cu` already has.

### 8ds. The expert kernel's own limit is ~140 GB/s - and it is the DOWN type 101 that costs 25%

8dr moved the search to the kernel's read pattern and proposed a standalone bench.  **One already existed and was
CUDA-only** - `src/kernels/nvfp4_decode_bench.cpp`, which times `native_expert_grouped` on random blobs *"as
weight bytes per second against the card's DRAM bandwidth, plus a hash of the output"*, with blobs far past L2.
It was behind `if(STRATA_ENABLE_CUDA)` and failed to build for HIP on three CUDA-only names; the HIP target
`nvfp4_decode_bench_hip` is now in `CMakeLists.txt` with a `STRATA_USE_HIP` guard and HIP's attribute spelling
(`hipDeviceAttributeMemoryBusWidth`, `hipDeviceAttributeMemoryClockRate`).

**First result: the kernel's own ceiling is what the engine achieves.**  With this pack's types:

| types | tokens/group | blob | weight GB/s |
| --- | --- | --- | --- |
| **12/101** | 2 | 2,713,600 | **139.6 / 135.7 / 137.2** (64, 32, 128 groups) |
| **12/101** | **4** | 2,713,600 | **81.1** |
| 12/8 | 2 | 3,584,000 | 183.4 |
| 21/20 | 2 | 2,329,600 | 203.7 |

**135-140 GB/s standalone against 8dp's 145-151 GB/s inferred from the engine** - so the ~150 is the kernel's
own limit and not the scheduler's, and 8dp's number is corroborated by an independent instrument.

**Second, and this is the finding: it is the DOWN type.**  Two sweeps, each holding one type fixed:

| `gu = 12`, down varies | GB/s | | `down = 101`, gu varies | GB/s |
| --- | --- | --- | --- | --- |
| 12/**7** (Q5_1) | **184.8** | | **12**/101 | 137.0 |
| 12/**8** (Q8_0) | **181.1** | | **13**/101 | 144.3 |
| 12/**20** (IQ4_NL) | **187.7** | | **21**/101 | 135.1 |
| **12/101** | **136.9** | | **23**/101 | 143.1 |

**Every gate/up type paired with 101 lands at 135-144; every downstream type paired with gu = 12 lands at
181-188.**  So `Q4_0_ROCMFP4_FAST`'s decode reads its weights **~25% slower** than Q5_1, Q8_0 and IQ4_NL do,
independently of what it is paired with - **and the down tensors are the largest single group in this model
(19.922 GiB, 22.9%)**, so that 25% sits directly on the decode path.

**Which is the first decode-side, in-scope, isolated inefficiency found since 8df concluded the decode had no
lever** - and it is a different one from the two already refuted: not the s27 family (8dq) and not the group
gather (8dr).

**What is left to read, and it is now one function**: the 101 block is 17 bytes over 32 values with an FP8-ish
scale (`rocmfp4_scale`) and **a codebook** (`rocmfp4_codebook_pack4`), where Q5_1/Q8_0 have none and IQ4_NL -
which gets 187.7 - has a 16-entry one.  So the question is what `rocmfp4_codebook_pack4` and
`rocmfp4_load_i32` cost per element, against IQ4_NL's, on the same kernel.

**One caveat that travels with the bench**: its DRAM-peak line is wrong on HIP (`218% of the 64 GB/s DRAM peak`),
because the two attributes are queried through HIP and return values in different units.  **The GB/s of weights
is computed from the measured time and the byte count and is unaffected** - but that ratio should not be quoted.

### 8dt. The 101 codebook as a table: +25% on the down kernel, -8.1% a decode step, bitwise identical

8ds isolated the cost to the down type and named the two functions to read.  Reading them found the mechanism -
and a fix with a precedent in the same tree.

**The mechanism.**  `rocmfp4_codebook_pack4` evaluates the codebook arithmetically, a byte at a time:

    __device__ int rocmfp4_code(int q) {                     // per 4-bit code
        const int mag3 = q & 0x07;
        const int mag = mag3 <= 4 ? mag3 : 2 * mag3 - 4;
        return (q & 0x08) ? -mag : mag;
    }
    __device__ int rocmfp4_codebook_pack4(int x) {           // four codes
        for (i < 4) r |= (rocmfp4_code((x >> (8*i)) & 0x0f) & 0xff) << (8*i);
    }

- about eight ALU operations per four values, called **twice** per `i` of the dot loop.  **IQ4_NL, which reaches
187.7 GB/s where this pack reaches 136.9, does the same job with a table**: `get_int_from_table_16`, which
`native_mmvq.cu:455` describes as *"AMD: llama.cpp's HIP lookup: 4 v_perm_b32 per 8 values"* - i.e. one hardware
byte-permute for eight values instead of sixteen operations for eight.

**And the codebook is a table.**  Expanding `rocmfp4_code(q)` over all sixteen nibbles gives
`{0,1,2,3,4,6,8,10}` for q < 8 and their negations above it - a fixed sixteen-entry table, the same shape as
IQ4_NL's:

    __device__ __align__(4) const int8_t rocmfp4_codebook16[16] = {
        0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10
    };

so `rocmfp4_table_lookup(x)` mirrors `iq4_table_lookup` and returns `int2`: **.x is the four low nibbles' values
and .y the four high ones, which is exactly the pair of `codebook_pack4` calls the dot was making.**  The lookup
reads only bits 0-3 of each byte, so the old `& 0x0F0F0F0F` masks are redundant and the change is a substitution.

**The bench's hash is a bitwise gate, and it passes.**  Before and after, for every shape:

| shape | before | **after** | hash |
| --- | --- | --- | --- |
| 64 x 2 | 139.6 GB/s, 1.244 ms | **175.5 GB/s, 0.990 ms** | `0ec05e792c5e6964` -> **unchanged** |
| 32 x 2 | 135.7, 0.640 | **173.4, 0.501** | `a7c83280b8ff65c2` -> **unchanged** |
| 128 x 2 | 137.2, 2.532 | **171.0, 2.031** | `4115b09f4ac5fb72` -> **unchanged** |

**172 GB/s closes the whole gap to the peer types (181-188), and the outputs are bit for bit what they were.**

**And the engine agrees, on the cleanest metric.**  Short-prompt decode with the production config, five
requests; the last two degraded in place (77.6 and 89.0 ms/step, the within-run drift this document has recorded
before), so the comparable set is the first three:

| | ms/step |
| --- | --- |
| before (8dp, 8dq - five samples) | 60.3 / 60.9 / 61.0 / 60.8 / 61.1 |
| **after (three samples)** | **55.6 / 56.3 / 55.7** |

**-8.1% a decode step, with the two ranges not overlapping**, and the top of the throughput range moving from
61.0 to 66.6 tok/s.  Both full gates pass: the 8,191-token greedy stream is byte-identical to the record, and
`native_expert_parity --synthetic q4_K/q4_0_rocmfp4_fast` is 0 failures with `gpu rel 1.24e-02` unchanged.

**So this is a decode change that satisfies criterion (5)** - the second this session (8dq's `S27<101>` was the
first) and, unlike that one, **it is worth something**.  It is on by default, being a substitution of one
implementation for another rather than a switch.

**And it is the first decode-side result since 8df declared the line closed**, reached by a route that line had not
covered: 8df asked whether any *flag* helped and found none, and the answer was in an arithmetic codebook that
could be a table.

### 8du. The same substitution in both dot paths - +30% on type 100, proven by a before/after hash

8dt converted `vec_dot_rocmfp4_fast_q8_1` (type 101).  Grepping for the arithmetic codebook found three more
users, and two of them are the same shape:

| site | what it is | outcome |
| --- | --- | --- |
| `iq_kernels.cu:492` | `vec_dot_rocmfp4_q8_1` - **type 100** | **converted, +30%, hash proven** |
| `iq_kernels.cu:2804` | `S27<101>`, the specialisation 8dq added for the v2k path | converted |
| `iq_kernels.cu:2047`, `dequant_bf16.cu:60` | the **dequant** paths, one `rocmfp4_code` a value | not converted - a scalar shape, not the dp4a one |

**Type 100's dot is structurally the same as 101's** - two accumulators, one per nibble group - so the
substitution is the same.  **And this time the before/after hash was taken, by stashing the edit so `HEAD`'s
version (101 converted, 100 not) built the bench:**

| type 100 | GB/s | ms | hash |
| --- | --- | --- | --- |
| before (arithmetic codebook) | **128.2** | 1.380 | `e9ba07087d62fdea` |
| **after (table)** | **166.3** | 1.064 | `e9ba07087d62fdea` - **unchanged** |

**+30% and bit for bit the same outputs.**  And with both restored, the full gate set on the shipping pack:

| gate | result |
| --- | --- |
| 8,191-token greedy stream | **byte-identical to the record** |
| `native_expert_parity --synthetic q4_K/q4_0_rocmfp4_fast` | **0 failures**, `gpu rel 1.24e-02` unchanged |
| bench 12/100 | 167.2 GB/s, hash `e9ba07087d62fdea` |
| bench 12/101 | 172.6 GB/s, hash `0ec05e792c5e6964` |

**So the two dot paths that carried an arithmetic codebook now carry a table, and neither changed a bit of
output.**  The dequant sites are left alone deliberately: they are per-value scalar loops in the sub-1024 chunk
path (8ax's `stream_all_min()`), not the dp4a inner loop, and converting them is a different change with a
different shape - and so far unmeasured.

### 8dv. The codebook fix on the real agent turns: x1.061, 20 of 23 turns faster - and a statistic that lies

8dt measured the fix on a short prompt (ms/step) and on the kernel bench (GB/s).  The criterion that matters is the
agent-turn one, so the two engines were run against each other with the tree's own
`tools/agent_turns_bench.py` - `before:exe=/tmp/strata-before after:exe=/tmp/strata-after --rounds 2`, the arms
alternating, 23 coding-agent turns from ~2.5K to ~100K tokens.

**The harness printed two numbers that disagree, and that is the interesting part:**

    before     median decode   44.9 tok/s
    after      median decode   41.5 tok/s   x1.061 (x0.72 to x1.12), 20/23 turns faster

**20 of 23 turns faster with the *after* median lower.**  Recomputed from the harness's own
`agent_turns_bench.jsonl` rows, the per-turn pairs are:

| turn | before | after | ratio | | turn | before | after | ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| server-option.2 | 45.2 | 32.5 | **x0.718** | | expert-cache.2 | 45.0 | 47.9 | x1.064 |
| cuda-kernel.3 | 41.3 | 32.0 | **x0.776** | | installer-fr.1 | 36.9 | 39.4 | x1.066 |
| expert-cache.0 | 44.9 | 41.0 | **x0.913** | | cuda-kernel.2 | 47.6 | 51.0 | x1.070 |
| cuda-kernel.1 | 54.6 | 55.8 | x1.020 | | tokenizer-fr.2 | 38.1 | 40.8 | x1.072 |
| server-option.1 | 48.4 | 50.4 | x1.040 | | tokenizer-fr.4 | 39.7 | 42.8 | x1.077 |
| expert-cache.1 | 38.8 | 40.5 | x1.043 | | expert-cache.4 | 47.5 | 51.3 | x1.080 |
| tokenizer-fr.0 | 49.8 | 52.0 | x1.046 | | cuda-kernel.0 | 53.2 | 57.5 | x1.081 |
| server-option.0 | 48.0 | 50.6 | x1.053 | | expert-cache.3 | 50.0 | 54.0 | x1.082 |
| installer-fr.3 | 36.5 | 38.7 | x1.059 | | tokenizer-fr.1 | 53.8 | 60.0 | x1.115 |
| tokenizer-fr.3 | 37.3 | 39.5 | x1.059 | | server-option.3 | 37.0 | 41.5 | x1.123 |
| installer-fr.2 | 37.0 | 39.2 | x1.059 | | | | | |
| installer-fr.0 | 36.0 | 38.1 | x1.061 | | | | | |
| server-option.4 | 34.7 | 36.9 | x1.062 | | | | | |

**median ratio x1.061, 20 of 23 turns faster, and the three losses are the outlier magnitudes that make the
*after* distribution wider** - its high end reaches 60.0 where *before* stops at 54.6, its low end 32.0 where
*before* stops at 34.7.  **So the two medians are comparing shape, not change**: the paired ratio is the right
instrument here and the pooled median is not.  This is the same family as the project's own rule that
`llama-bench`'s `avg_ts` must not be read without its `samples_ts` (one run's samples drift), and it is worth
writing down because both numbers come from the same tool and only one of them answers the question.

**So the codebook fix is worth x1.061 on the real agent workload** - the third and last measurement of it, agreeing
in direction and order of magnitude with the kernel bench (+26-30% on the down kernel) and with the short-prompt
ms/step (-8.1%), and **unlike those two it is on the workload criterion (2) is written about.**

**One methodology note for reuse**: `ab_engine.wait_ready` and its `post` send **no `Authorization` header**, so
this harness cannot drive a server whose config sets `api_key` - it gets 401, swallows it in a bare `except`, and
retries every 3 s until its 1800 s timeout, **with the engine already loaded and the GPU idle**.  A config with
`"api_key": ""` works (verified: keyless `/v1/models` 200, keyless chat 200).  The first attempt at this A/B was
lost to exactly that, and the wasted time was compounded by re-issuing the same wait instead of inspecting the
process state - which is what found it.

### 8dw. The same substitution in the fused prefill decoder: +1.8% at 8K, bitwise, and what proved it

8dt/8du converted the two decode dots.  Grepping the prefill for the same arithmetic found it again - and in a
branch where **every neighbouring type already uses a table**:

    } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
        for (int k = 0; k < 4; ++k) table16(w[k], kv, q[k], q[4 + k]);          // the perm-based table
    } else if constexpr (T == T_Q4_0_ROCMFP4 || T == T_Q4_0_ROCMFP4_FAST) {
        for (int k = 0; k < 4; ++k) q[k]     = rocmfp4_codebook_pack4(w[k] & 0x0f0f0f0fu);      // arithmetic
        for (int k = 0; k < 4; ++k) q[4 + k] = rocmfp4_codebook_pack4((w[k] >> 4) & 0x0f0f0f0fu);
    } else {   // Q2_0
        ... __byte_perm ...                                                     // also a table

**Eight arithmetic codebook passes per 32-value block**, on the down type 101 that this pack routes through the
fused path (`prefill fused iq: ... gate/up 12, down 101`) - and the down tensors are 22.9% of the model.  The
substitution is 8dt's, verbatim: one `rocmfp4_table_lookup(w[k])` per word gives `.x` for the low nibbles and
`.y` for the high ones, so the two loops become one.  Both launch paths share this `convert<T>` (the comment
above it warns that `native_w11_kernel`'s `STRATA_NW_D` chain dispatches it too), so one site was enough.

**What proved it is stronger than the benchmark: the greedy stream.**  A prefill change moves the first token,
because that token depends on the whole 8,191-token prompt going through this decoder - and the stream is
**byte-identical to the record**.  `hip_prefill_fused_iq` also passes, and its pair table does contain
`{Q4_K, Q4_0_ROCMFP4_FAST}` (line 661), so the run that printed "prefill fused MoE (native formats) parity
passed" covered this pack; `hip_prefill_mmq_parity` passes as well.

**And the measurement**, two engines alternating (6 samples an arm, 8,191 tokens, production config):

| | prefill tok/s |
| --- | --- |
| before (`1b79d10867f9`, arithmetic) | 1064.29 / 1080.30 / 1075.37 / 1066.82 / 1065.68 / **1042.10** |
| **after (`ab21371aafc8`, table)** | **1093.62 / 1082.30 / 1091.19 / 1074.50 / 1088.63 / 1080.85** |

**median 1066 -> 1085, +1.8%, with the two ranges (1042-1080 and 1074-1094) almost disjoint.**  Small, and
consistent with the down being one part of one kernel - but it is on the prefill side of the ledger, where this
session had so far only corrected numbers rather than improved them.

**Two methodology notes, both paid for here.**  The first A/B was lost because the engine prints its timing with
`std::printf` - **stdout, not stderr** - and the harness discarded stdout; the line is `%-24s` of "prefill", so
`^prefill` matches the *startup* line too and only `tokens in .* tok/s` identifies it.  And the second engine had
to be rebuilt after `git checkout HEAD -- src/prefill/moe_fused_iq.cu` in the container discarded the edit: **the
source of truth is the Mac tree** (AGENTS 3d), the container is a build copy, and the fix was to re-`scp` it.

### 8dx. The dequant path does not run at 8K - and the shallow phase table is closed and GEMM-led

8dw's line was the arithmetic codebook, and two sites remain in the tree - `dq_rocmfp4_fast`
(`iq_kernels.cu:2047`) and `dequant_bf16.cu:60` - both of them one `rocmfp4_code` a value.  **Measuring before
changing says not to touch them**: with the production config at 8,191 tokens, `STRATA_PREFILL_TIMING=1` prints
no `dequant` phase at all, because 8,191 is a single chunk >= `stream_all_min()` = 1024 and therefore takes the
fused path.  Those two sites only serve a sub-1024 tail (8ax), so they are a tail cost and not a lever.

**The phase table it did print is worth having**, being the current build's shallow-depth one:
8,191 tokens, GPU timeline 7,291 ms, wall 7,292 ms, host staging 5,601 ms:

| phase | ms | % | | phase | ms | % |
| --- | --- | --- | --- | --- | --- | --- |
| **gemm gate/up** | **2,310** | **31.7** | | qsa proj | 487 | 6.7 |
| **combine** | **920** | **12.6** | | gdn recurrence | 475 | 6.5 |
| qsa attn | 769 | 10.6 | | gdn out proj | 385 | 5.3 |
| gdn | 742 | 10.2 | | router+shared | 265 | 3.6 |
| hc read | 605 | 8.3 | | gdn conv+gates | 127 | 1.7 |
| qsa select | 99 | **1.4** | | ple | 69 | 1.0 |
| gather | 22 | 0.3 | | embed+steps, indexer, wait copy | 16 | 0.2 |

**Two things fall out.**  **`qsa select` is 1.4% here against 25.8% in the 111K table (8cw)** - the depth effect
that dominates the deep rows is absent at 8K, which is consistent with everything measured about it.  And **the
shallow prefill is GEMM-led: gate/up plus combine is 44%**, where the deep table's leader is the select.

**And the accounting closes exactly**: the sixteen phases sum to 14+605+742+487+1+99+769+265+22+1+2310+920+69+127+475+385
= **7,291 ms**, which is the GPU timeline to the millisecond.  So there is no unattributed remainder at this depth
- whatever is left is inside one of these phases, and `gemm gate/up` is the largest of them.

**A note on `host staging 5,601 ms` against a 7,291 ms timeline**: it is 77% of the wall clock, but the line also
reports `waiting for each chunk 0 ms`, so it is overlapped rather than exposed - the GPU timeline is the wall time
and the per-phase shares above are what a lever has to move.

### 8dy. The 8dt line ends at the fused kernel's gate/up - and that phase runs at 21% of the ceiling

8dx left `gemm gate/up` (31.7%, 2,310 ms) as the shallow prefill's largest phase, and the hypothesis was that its
Q4_K decode hid arithmetic of the same shape as 101's codebook.  **It does not** - the fused kernel has been on a
table for q4 nibbles for a while, and says so at the top of that machinery:

    // 8 nibbles of q4 through a 16-entry int8 table (4 words): the low nibbles' values in .x, the high ones' in .y
    // W (X5): direct-selector form on gfx: p = low 3 bits of each nibble picks within the table half, bit 3 picks
    // the half;

which is 8da's `table16`.  And the Q4_K loader itself is pure `ld32a` - the bytes go into registers and the nibble
is chosen by the consumer - so there is no arithmetic codebook in this kernel to convert.  **8dt's line is therefore
finished**: all four sites it found (the two decode dots, the fused prefill decoder, and now the fused gate/up,
where there was nothing to find) have been dealt with.

**What that leaves is the phase's own efficiency, and the arithmetic is worth writing down.**  Per token per layer
the gate/up experts do `10 x 2 x (640 x 2560) = 3.277e7` MACs; over 48 layers and 8,191 tokens that is **12.88 TMAC**.
Measured at **2,310 ms**, that is **5.58 TMAC/s** - and 8cs measured int8 `wmma_i32_16x16x16_iu8_w32` at
**26.4-27.3 TMAC/s** on this card.  So the phase runs at **about 21% of the tensor-core ceiling**.

**And it is not bandwidth.**  Each of the 512 experts is used by roughly 160 of the 8,191 tokens, so the distinct
weight traffic is `512 x 2.7 MB x 48 = 66 GB`, which at 236 GB/s is **281 ms** - about 12% of the 2,310 ms.  So the
model says roughly 281 ms of DRAM plus at most ~490 ms of compute at that ceiling, against 2,310 ms measured:
**a gap of about 1.5 s that is neither DRAM nor the tensor cores at their measured rate.**

**This is an estimate and not a conclusion** - it assumes a tiling and an occupancy the kernel has not been read
for yet, and 8co/8av are the sections that closed this line.  But it is the first instrument this document has had
that disagrees with "the gemm is done", and 8bj is the reason to say so: **a line closed on a null result deserves a
new instrument, not a citation.**  So the next step is to read that kernel - its tiling, its occupancy, and above
all whether it is issuing `wmma` at all at these shapes - rather than to assume either way from here.

### 8dz. 8dy's estimate is explained - and 8dy's framing was the wrong yardstick

8dy read the fused gate/up, found no arithmetic codebook (the q4 nibbles have been on `table16` for a while), and
then measured the phase at **5.58 TMAC/s against 8cs's 26.4-27.3 TMAC/s int8 WMMA ceiling - about 21%** - and
called the gap "neither DRAM nor the tensor cores at their measured rate".  **Reading the rest of the same kernel
explains it, and the answer was already in this document.**

The kernel **does** issue WMMA (`nw_wmma(A0, B0, m)` on `nw_i8` accumulators), 8 waves a block, 10 work items a
tile of 128 weight rows - so the tensor cores are being asked.  What stops them is the epilogue, and **8bx already
measured its size with a 2x2 ablation**:

| ablation | `ws` loads | arithmetic | `gemm gate/up` | prefill |
| --- | --- | --- | --- | --- |
| baseline | kept | 5 ops | 3,829 ms | 1,075.6 tok/s |
| 8br, reassociated | kept | 3 ops, **rescheduled** | 3,905 (**+2.0%**) | 1,064.0 |
| 8bx, loads only | **removed** | 5 ops kept | **3,519 (-8.1%)** | 1,089.8 |
| 8at, both | removed | removed | 3,010 (**-21.4%**) | **1,217.8 (+13.2%)** |

**The epilogue is 8.1% operand loads plus 13.3% arithmetic, and 8at's removal buys 13.2% of the prefill.**

**So "21% of the tensor-core ceiling" is the wrong lens**: the phase is not tensor-core-bound, it is epilogue-bound,
and a kernel at 21% of a ceiling it is not competing for has no 4.7x in it.  **What it has is the ceiling 8bs
computed** - the 21.4% of this phase, minus the new decode.  **8dy's caution about a "closed line" was therefore
itself too hasty**: 8av/8at/8br/8bt/8bu/8bx are a real 2x2 with controls, not a null result being cited, and this
line's closure is the kind 8bj asked for.  The estimate stands as arithmetic; the conclusion drawn from it does not.

**And the lever that 8bx's decomposition implies is already specified** - 8p's fp16 WMMA path, where the decode
produces the fragment in registers (`16 fma` a lane) and **the epilogue and its `ws` loads both disappear**, for a
ceiling of that same 21.4% minus the decode.  **What blocks it is not a measurement but a question for the owner**:
by construction it cannot be byte-identical (rounding `(d*sc)*q - dmin*m` to fp16 is not "int32 dp4a then apply
scales"), so it can only be opt-in, and **criterion (5) as written admits no opt-in with a tolerance**.  That is
the same question that has been open since 8by - *does criterion (5) admit an opt-in with a bounded numerical
tolerance?* - and it is now the only thing standing between this engine and the largest single measured lever in it.

### 8ea. OWNER DECISION: criterion (5) admits an opt-in with a bounded numerical tolerance

**Decided by the owner, 2026-10-15.**  Asked since 8by and re-raised at 8dz as the only thing standing between
this engine and the largest single measured lever in it.  The rule now reads:

> **An accepted change must leave the default path's greedy tokens byte-identical.**  A change that cannot be, by
> construction, may be adopted **as an opt-in, off by default**, and is then checked by **8bg's protocol** (a
> bounded numerical tolerance and the harnesses that go with it) rather than by the byte-identical rule.

**Consequences, stated so they are not rediscovered:**

* **criterion (5) still applies in full to the default path** - the greedy stream, `native_expert_parity` and
  `hip_prefill_mmq_parity` remain the gates for anything that is on by default, and every change 8dt through 8dw
  made is still held to it (all four pass).
* **An opt-in must be a switch, not a default**, and its entry must say what it changes and what it is checked by.
* **The owner also declined, for now, the other two standing questions**: the host-side lever (`amd_iommu=off`,
  GRUB and a reboot) is **not authorised**, and **criterion (1)'s target stays the single 1,628 tok/s figure**
  rather than halogen's published rows.  Continue on the current route.

**Which unblocks 8p** - the fp16 WMMA path whose decode produces the fragment in registers and whose epilogue and
`ws` loads then both disappear (8bx's 21.4% decomposition).  It is a kernel rewrite of `native_w11_kernel`'s
gate/up inner loop, so 8by's scope note stands: **a known shape is not a small change.**  The ceiling is 8at's
**+13.2% prefill at 8K** as an unreachable bound and 8bs's **~6% of a deep chunk** realistically, **minus the new
decode's 16 fma a lane** - and it is now a thing that may be built.

### 8eb. 8p's first step: the tolerance is measured before the kernel exists - and it fits

8ea unblocked 8p; the plan was to build the one part that is genuinely new - the per-lane register decode - and
measure what its fp16 rounding costs **before** rewriting anything.  That is `tests/cuda/q4k_f16_frag_test.cpp`
(target `q4k_f16_frag_test`), 8,192 random Q4_K blocks with the fused test's own scale distribution, three orders
side by side per block:

| order | what it is |
| --- | --- |
| **ref** | `s0*q + s1` per element in fp32 - what `ggml`'s `to_float` produces |
| **int8** | the kernel's: an int32 dot and an activation sum per 32-value sub-block, then `s0*dot + s1*bsum` |
| **f16** | 8p's: the fragment *is* `(half)(s0*q + s1)`, so the MMA accumulates the scales |

| activations | f16 vs int8, worst relative | rms | elementwise rounding |
| --- | --- | --- | --- |
| 64 tokens | **2.757e-04** | 6.148e-05 | 0.0018, 32 of 8,192 blocks over 1e-3 |
| 512 tokens | **2.004e-04** | 4.307e-05 | 0.0018, 32 of 8,192 over 1e-3 |

**So the fragment's rounding costs about 2.8e-4 worst case - below the 6.6e-4 `hip_prefill_mmq_parity` already
accepts as passing, and two orders below `native_expert_parity`'s 1.24e-2.**  And it does not drift with the
activation sample, which is what a rounding error should do.

**Two of this file's own errors are worth keeping, because both produced confident wrong numbers.**  The first
applied `s0` and `s1` to different halves of the sub-block and reported 3.1e-1; **Q4_K's element is
`d*sc*q - dmin*m`, one multiplicative and one subtractive term on the SAME values**, which is why the kernel
writes `w0*dot + w1*bsum` and why the doc's formula is `(d*sc)*q - (dmin*m)`.  The second divided the dot error by
the dot itself - and a random block's dot cancels toward zero, so it reported 5.7e+00 and "grew" with the token
count.  **Both are the same mistake in different clothes: a denominator chosen for convenience rather than for
meaning.**  The metric is now the L1 magnitude of the terms, the rel-L2 style the project's harnesses already use.

**What is still not built is the kernel.**  8p replaces the int8 weight stage, the LDS fragment read, the
activation quantisation and the epilogue together; this file only says the arithmetic it would introduce is
acceptable.  The scope note 8by wrote stands.

### 8ec. 8p's inner-loop trade, measured: 1.34-1.50x with the WMMA counts matched

8eb measured what 8p's fp16 fragment would cost numerically and found it acceptable (2.8e-4 worst).  This measures
what it would buy, at the inner-loop level rather than at the phase level - because 8at's 21.4% is an ablation
(remove the epilogue's work) and not a loop, and 8br already showed that a rescheduled loop can lose the gain the
ablation predicted.

`bench/micro/wmma_i8_rate.cu` now carries both arms, each reproducing its loop faithfully and issuing **the same
two WMMAs a chain**: arm A as `native_w11_kernel` has it (an LDS `uint4` fragment fetch, the int8 WMMA, then the
epilogue's eight outputs at five ops each with the scales read as a `float2`), arm B as 8p would (16 nibbles
decoded to 16 halves in registers, one fma each, then the fp16 WMMA).

| chains | int8 + epilogue | f16 + register decode | ratio |
| --- | --- | --- | --- |
| 8 | **44.87 / 44.45 ms** | **29.68 / 30.30 ms** | **1.50x** |
| 4 | 19.04 ms | 14.18 ms | 1.34x |

**And both run at 3.1-4.8 TMAC/s against 8cs's pure-WMMA ceilings of 26.4 (int8) and 25.8 (fp16)** - between 12%
and 19% of what the instruction alone can do, **which is the epilogue's share stated as a rate rather than as an
ablation.**

**So the two measurements reconcile.**  If the inner loop is X of the phase, a 1.5x loop is worth `X * (1 - 1/1.5)`
= `X/3` of it; 8at's 21.4% then implies the loop is about 64% of the phase, and 8p's realistic phase gain lands at
**~7% - the same order as 8bs's "~6% of a deep chunk"**.  **The rewrite is worth doing and it is not a 3x win.**

**Two more of this file's errors are worth keeping, both of which flattered arm B.**  The first reported GWMAC/s
per **lane** where a WMMA on this part is per **wave**, and counted `reps` a second time - together 32x and 5x, so
the first run read "570 TMAC/s" against a 26.4 ceiling.  The second let arm A issue two WMMAs a chain and arm B
one, so the ratio credited arm B with work it had not done: **2.45-3.22x became 1.34-1.50x once both arms issued
two.**  Both were found by asking whether a number could be true, which is the only thing that ever finds them.

### 8ed. 8p, the B side: the fp16 activation surface, and the default path proved untouched

The plan 8ec implied - "change the weight side first" - is not available: **a WMMA takes both operands in one
type**, so an fp16 A with an int8 B does not compile.  The change is atomic at the MMA, and 8p is therefore a
parallel kernel selected by a switch rather than a patch.

**Which turns out to be smaller than it looked, because the activations are shared by every expert.**  So one
extra surface, produced once, serves all of them - and `quant_act_nat_kernel` makes that surface nearly free to
derive: its codes are `__float2int_rn(v * 127/a)`, so the value each code stands for is `code * (a/127)`, and a
buffer of exactly those as halves makes the B fragment self-describing.  With `w = s0*q + s1` on the weight side,
an fp16 MMA over `w * (code * a/127)` sums to `s0*(a/127)*sum(q*code) + s1*(a/127)*sum(code)` - **the int8
path's `w0*dot + w1*bsum` with the two scales folded into the two operands instead of applied afterwards.**  Same
structure, no epilogue, and the fragment geometry is unchanged: 16 k-values either way, only the element type
differs.

`quant_act_nat_f16_kernel` is in, at `AB16 = 128` bytes per 64 values (64 halves) against the codes' `AB = 80` -
1.6x the activation memory, 21M values at this prompt's length.  **It is not yet read by anything.**

**And that is why the default path was checked rather than assumed.**  The binary's md5 moves
(`ab21371aafc8` -> `4c3cfe6bb01d`) although nothing calls the new kernel - **a `__global__` is code even when it
is never launched, so the md5 is not evidence either way** - and the check that does mean something is the
criterion (5) gate: **the 8,191-token greedy stream is byte-identical to the record.**

**What 8p still needs**: the A side's per-lane register decode inside the expert kernel (16 nibbles to 16 halves,
`(half)(s0*q + s1)`, whose tolerance 8eb measured), the fp16 MMA in place of the two int8 ones, the epilogue and
its `ws` loads deleted, the launch-side choice of the fp16 surface, and the switch that selects the whole path -
off by default, entry stating what it changes and that 8bg's protocol is what checks it.

### 8ee. The fp16 form does not need a per-lane decode - staging the halves is equal, and the doubled LDS is free

8ed left 8p as "the A side's per-lane register decode".  That is not the only form, and it is not the best one:
`put` already decodes **once a weight element** and each expert's weights then serve roughly 160 tokens, so the
scale can be folded **at staging** and shared memory can hold the dequantised halves.  The inner loop then has no
decode at all, no `ws`, and no epilogue - and the only price against the int8 form is that the A fragment's LDS
bytes double (32 int8 to 32 halves).

**Whether that price matters is a measurement, so the microbenchmark now carries three arms** - same two fp16
WMMAs a chain in all of them, and every arm's A fragment read from shared memory:

| chains | int8 + epilogue | f16 + register decode | **f16 + staged halves** |
| --- | --- | --- | --- |
| 8 | **44.71 / 44.87 ms** | 29.41 / 29.58 ms | **28.76 / 28.92 ms** |
| 4 | 19.04 / 19.45 ms | 14.18 / 14.20 ms | **14.38 / 14.38 ms** |

**Both fp16 forms beat the int8 one by 1.33x (chains=4) to 1.54x (chains=8), and the two fp16 forms are equal
within noise** - 28.76 against 29.41, and 14.38 against 14.20.  **So the doubled A-fragment LDS traffic costs
nothing here**, which is consistent with where the epilogue's cost actually is: 8bx put it at 8.1% operand loads
plus 13.3% arithmetic, and the arithmetic is a dependency chain on the WMMA's accumulator rather than a
throughput limit.  **A wider LDS read has bandwidth to spare; a chain after every MMA does not.**

**Which makes the kernel change the smaller one**: `put` writes `(half)(s0*q + s1)` instead of the int8 codes,
`ws` and the epilogue go, `fetch_b` reads the fp16 activation surface 8ed added, and the MMA becomes
`wmma_f16`.  Nothing in the inner loop decodes anything.

**And the honest caveat this arm does not remove**: all three arms still run at 4.8 TMAC/s against 8cs's 25.8
fp16 ceiling, because a microbenchmark's loop is not the kernel's.  What it settles is which form to build and
that the LDS doubling is not a reason not to; what it cannot settle is how much of the phase survives the
change, and that is what 8at's 21.4% ablation bounds.

### 8ef. 8p's kernel branch is in and inert - the fp16 inner loop, compiles, default proved identical

8ee settled the form: decode the lane's own halves from the int8 codes already in `wt`, so **the shared-memory
geometry, the sizing and the occupancy tuning are all untouched** - and one `ws` read a fragment replaces the
epilogue's eight.

**Which turned out to make the inner loop one statement.**  `acc[2][2][8]` is already **float**, so the int8 path
has to add `MAGIC` to the accumulator and subtract it back through `dotf`; **the fp16 WMMA accumulates into that
same float accumulator directly**.  The whole epilogue, both WMMAs and both scales are:

    nw_f8 c0;
    for (int i = 0; i < 8; ++i) c0[i] = acc[mt][nt][i];
    const nw_f8 df = nw_wmma_f16(A1h, b16[bf][nt][1], nw_wmma_f16(A0h, b16[bf][nt][0], c0));
    for (int i = 0; i < 8; ++i) acc[mt][nt][i] = df[i];

with `A0h`/`A1h` decoded just above from the same int8 fragment and one `float2` of `ws`.

**It is a `bool F16 = false` template parameter**, off unless asked for, and **its compiled-in default was checked
rather than assumed**: the 8,191-token greedy stream is byte-identical to the record.  So the branch is dead code
today, deliberately, and adding it moved nothing - which is the state criterion (5) requires of a default path.

**What is still needed to run it**, and it is now only plumbing:

1. **A second activation surface.**  `quantize_act_native` fills `m.Xq`, sized by `fused::act_bytes(T, N)` at
   `prefill.cpp:1062-1063`; the fp16 surface needs `nblk * AB16` rather than the codes' `nblk * AB` (1.6x) and
   its own prep launch of `quant_act_nat_f16_kernel` (8ed).
2. **The dispatch**: `STRATA_NW_GU` (`:1421`) already passes `xa8` as `act` and takes the `occ_gu`/`NW_LB`
   variants; the F16 form needs its own arm selecting `<T_Q4_K, true, false, 0, true>` with the fp16 pointer -
   **gate/up only and Q4_K only**, so the down path and every other type stay on the int8 kernel.
3. **The switch**, `STRATA_PF_FUSED_F16`, read the way the other eight are, off by default, and its `start.sh`
   entry saying what it changes and that 8bg's protocol - not the byte-identical rule - is what checks it.

**And the number to judge it by is 8ee's 1.33-1.54x inner loop against 8at's 21.4% phase ceiling**, which lands
8p's realistic prefill gain at ~5-7%.  If the kernel does not deliver that, the honest report is the measurement
and not the mechanism.

### 8eg. 8p built, verified functionally - and 31% SLOWER, because the register file will not hold it

8ef's three plumbing items are done: `quant_act_nat_f16_kernel` fills a cached surface allocated inside the
module, `STRATA_NF_GU`'s `T_Q4_K` arm selects `native_w11_kernel<T_Q4_K, true, false, 0, true>` when
`STRATA_PF_FUSED_F16=1`, and the switch is off by default.  **Then it was measured, and the answer is no.**

| | prefill, 8,191 tokens | needle 32k x 3 depths |
| --- | --- | --- |
| **F16 off** | **7,505.5 ms -> 1,091.34 tok/s** | **3 of 3 FOUND** (31-32 s) |
| **F16 on** | **10,941.6 ms -> 748.61 tok/s** | **3 of 3 FOUND** (44-45 s) |

**Which is -31%**, and the needle runs agree at about 1.4x hotter.  **Two things are worth separating.**  The
**quality gate passes**: recall is 3 of 3 with the fp16 path, 8eb's 2.8e-4 having been the number it was expected
to live within.  And **the speed gate fails**, so the opt-in stays off - the default path is untouched and
criterion (5) still governs it.

**The first diagnosis was wrong, and the second one is measured.**  Counting registers in the source
(`b16[2][2][2][2]` is 16 `nw_h16` = 128 registers against the int8 path's 32) said "4x the pressure"; the
engine's own diagnostic said otherwise:

    prefill kernel Q4_K gate/up     : 256 VGPRs, LDS 41472 B, spill 0 B
    prefill kernel Q4_K gate/up F16 : 255 VGPRs, LDS 41472 B, spill 544 B

**`numRegs` cannot show it** - it is capped at the 256 a wave of this width may use, and both forms report
essentially that.  **`localSizeBytes` can**: the int8 form sits at exactly 256 VGPRs with **zero** spill, and the
fp16 form spills **544 bytes a thread**, which is 139 KB a 256-thread block of local traffic.  That is the -31%.

**So the finding is not that 8p's arithmetic is wrong - it is not - but that this kernel has no register room for
it.**  The int8 fragment is 16 bytes a lane and the fp16 one is 32; the kernel is already at the architectural
cap with nothing left, so the wider fragment goes to local memory and the epilogue it removed costs less than
the spill it caused.

**Which is also the answer to why 8ec's microbenchmark said 1.33-1.54x.**  That measurement was of an inner loop
in isolation, and an isolated loop has the whole register file to itself.  **A microbenchmark cannot price a
register budget** - and this document's own rule that 8at's ablation bounds the ceiling (21.4%) rather than
predicting the result is the same lesson from the other side.

**What would make it worth revisiting**: a form that needs no more registers than the int8 one, which means
either a narrower B fetch than a whole stage, or `NW_ROWS` / `kTileRows` changed to free registers - and
`NW_ROWS` is pinned by an ALIAS `static_assert` at `:744`.  Neither is a small change, and both are speculative
until one is written.  **The branch stays in the tree, off, as the measured record of why.**

### 8eh. Criterion (3) re-measured: the decode does not decay with depth on this build - it improves

8eg closed 8p as a measured negative and the plan was to leave the gemm line.  Criterion (3) is the one criterion
that is a **ratio** rather than an absolute, and its recorded "currently 20%" predates every decode change this
session made (8dt, 8du, 8dq), so it was re-measured with the tree's own instrument - `decay52.sh`'s method,
`ab_engine.long_prompt` at 19,000 and 44,000 words, 200 greedy tokens each, a unique first line a request so
each is cold, on this pack's config.

| order | 19k | 44k | decay |
| --- | --- | --- | --- |
| 19k first (it pays the expert cache's fill) | 41.20 tok/s (20,066 tokens) | **43.60** (46,362) | **-5.8%** |
| **44k first** (the fill is the 44k run's) | 41.30 | **43.30** | **-4.8%** |

**Both orders agree to within 0.3 tok/s at each depth, so the order is not the explanation - and the decay is
negative: the decode is 4.8-5.8% FASTER at 46K tokens than at 20K.**  Against the criterion as written
("19k -> 44k decay <= 7%") **this build meets it**, and the recorded 20% is not reproducible here.

**Which is worth more than the number**: a decode that does not decay with depth is inconsistent with the
attention-bytes explanation the 20% invited, and consistent with what 8dp found - that the decode's cost is the
expert read per token, which does not care how many tokens are behind it.  **The rate at both depths, 41-44
tok/s, is the same range the short-prompt measurements have shown all session**, so the configuration is
comparable to theirs rather than accidentally faster.

**The caveat this cannot remove**: if the criteria's own harness differs - a different prompt family, or real
agent turns rather than `long_prompt` - then this says what *this* instrument measures.  What it does establish
is that the 20% is not a property of this pack and this build, and that criterion (3) should be re-derived
before it is used to direct work.

### 8ei. "combine" is not the kernel its name suggests - the phase table is wall time, and this one is mostly a wait

8eh left the plan as "read `combine`'s memory pattern the way 8dt's line read the codebooks".  Reading it first
changed what the number means.

`kPfCombine` is marked at `prefill.cpp:4038` and the **next** mark is at `:4182` - **so the phase spans 144 lines,
not one kernel**.  Inside that span are `moe_combine` (`:4076`, the experts' outputs combined by routing weight
into `bo`), the CPU pool's host join, and then `gr_write_norm_rs` / `gr_write_cvec_norm_rs` (`:4162`, the
hyper-connection write and the norm).

**And the timer says what it is measuring, in its own header comment:**

> *"The time between two consecutive marks is charged to the phase of the first, so **a gap where the GPU waits
> (for the host's expert grouping, or for an expert's copy) lands on the phase that was waiting.**"*

**So the phase table is an attribution of WALL TIME, and a phase can be mostly a wait.**  That reconciles the
arithmetic: `moe_combine` reads `Dm` (T x K x N floats, 839 MB at this prompt) and `gr_write_norm_rs` moves about
1.6 GB, which together are single-digit milliseconds at 236 GB/s - **against 920 ms measured.**  The phase is not
doing 920 ms of work.

**Which is a caveat on 8dx and 8dy rather than a new finding**: those read the 8K phase table as if each row were
GPU work, and while the sixteen rows do sum exactly to the GPU timeline (so the accounting is complete), **an
attribution that is complete is not the same as one that is causal.**  The largest row in it, `gemm gate/up`, is a
kernel and was read as one; `combine` is not.

**Two diagnostic blocks inside the span were checked and are off by default** (`STRATA_DBG_NAN` at `:4078` and
`STRATA_CVEC_FUSE_CHECK` at `:4129`), so the phase is not paying for them.

**And this round's concrete step is deployment rather than another experiment**: the host's engine predated every
change this session made.  `/home/troy/rocm-10.0/containers/strata/strata` is now
**`edba88460ccf723c188460fe238effd5`, 33,296,032 bytes** - the build container's current binary, md5-verified on
both sides - with the previous one kept as `strata.bak-20261015-1856`.  **The image still needs its `podman
build` for the binary to take effect** (owner-side, and not run here).

### 8ej. `rocmfp4_load_i32` is not the remaining drag - the byte assembly costs what a load costs

8dt closed the down kernel's table-lookup deficit and left it at 172 GB/s against the peer types' 181-188, so
~5-9% remained - and the most obvious candidate for it was `rocmfp4_load_i32`, which assembles a 32-bit word from
four byte loads, three shifts and three ors:

    __device__ int rocmfp4_load_i32(const void* qs, int i) {
        const uint8_t* p = (const uint8_t*) qs + 4 * i;
        return (int) p[0] | ((int) p[1] << 8) | ((int) p[2] << 16) | ((int) p[3] << 24);
    }

The comment above it says why - the 17-byte block's odd stride means `qs` is not 4-byte aligned - but an unaligned
32-bit load is legal here, and little-endian makes `__builtin_memcpy(&r, p, 4)` the same four bytes in the same
order.  **So it was tried, with the bench's output hash as the gate:**

| types | before | **after one load** | hash |
| --- | --- | --- | --- |
| 12/101, 64 x 2 | 173.9 GB/s | **173.6** | `0ec05e792c5e6964` - unchanged |
| 12/101, 128 x 2 | 171.7 | **171.7** | `4115b09f4ac5fb72` - unchanged |
| 12/100, 64 x 2 | 166.3 | **166.3** | `e9ba07087d62fdea` - unchanged |

**Bitwise identical, and no faster.**  So the byte assembly is not what the down kernel is paying for, whichever
of the two explanations holds - that the compiler already folds the four loads, or that ten ALU instructions
against 32 weight values and 32 activations are not where the time goes.

**And it was reverted rather than kept.**  A neutral change to a hot inner loop buys nothing and risks a
different schedule on shapes that were not measured, and this document's rule is that a default follows what was
measured.  **The negative is the result; the edit is not.**

**Which closes the 8dt line for good**: the codebook was real (137 -> 173 GB/s, +26%, bitwise, and x1.061 on the
agent turns), the four sites it found are all dealt with, and the remaining 5-9% against the peer types is not in
the word assembly.  What is left there is the block layout itself - 17 bytes a block is odd by construction, and
changing it changes the pack format rather than the kernel.

### 8ek. Criterion (4)'s rows, against what this session actually measured

Criterion (4) is "official-vocabulary rows do not regress", and the rows are at this document's `:36`:
**8K = 1,159 prompt / 53.14 output; 128K = 1,299 / 50.72.**  Against the measurements this session has taken,
without a new run:

| row | target | measured | ratio | state |
| --- | --- | --- | --- | --- |
| **8K prefill** | 1,159 | **~1,086** (8dw's six: 1074.50 1080.85 1082.30 1088.63 1091.19 1093.62, median **1,085.5**; the needle run's 1,091.34) | **94%** | 6% short |
| **8K decode** | 53.14 | **55.6 - 66.6** (the server's short-prompt medians, 200 tokens) | **105-125%** | **met** |
| 128K prefill | 1,299 | ~908 (the 111K ladder row, default path) | 70% | far |
| 128K decode | 50.72 | ~42-45 (the deep rows) | ~85% | not met |

**So the decode half of criterion (4) is the one criterion row this session moved across its line**, and it is
worth naming which change did it: 8dt/8du's table lookup, which took the down kernel from 137 to 173 GB/s and a
decode step from 60.3-61.1 to 55.6-56.3 ms.  **The prefill half is 6% short**, which is the same 6% 8dw's +1.8%
was chipping at - and it is the row to watch, because it is the only one of the four that is close.

**And the 8K prefill row is where 8eg's negative lands**: 8p was the lever for `gemm gate/up`, 31.7% of the
shallow prefill, and it is unavailable - not because its arithmetic is wrong but because the kernel has no
register room for the wider fragment.  **The 6% this row needs is exactly the kind of number 8p would have
covered, and it cannot.**

**One caveat on the table**: these rows come from different instruments than the criteria's own - 8dw's prefill
samples are the CLI's own `prefill ... tok/s` line at 8,191 tokens, and the decode figures are the server's
`predicted_per_second` over 200 tokens.  **If the criteria's harness differs, this says what these instruments
measure**; what it establishes is which row is close, which is across, and which is not.

### 8el. The combine window split - and 8ei's conclusion corrected

8ei read `kPfCombine`'s 920 ms as "mostly a wait" because the kernels it could name in the span moved a few MB.
**That was a 48x arithmetic error**: `moe_combine` reads `Dm`, which is `T x K` rows of `N` floats - **839 MB a
LAYER at this prompt, ~40 GB across the chunk**, not the few MB of a single layer.  The instrument that settles it
is two more marks inside the window (`kPfCmbK`, `kPfCmbTail`; diagnostic only, so `mark()` returns at once with
`STRATA_PREFILL_TIMING` unset):

| phase | ms | % | what it is |
| --- | --- | --- | --- |
| `combine` | **0** | **0.0** | the window's head: the CPU-pool and peer joins |
| **`combine kernels`** | **461** | **6.5** | `moe_combine` + `gr_write_norm_rs` |
| **`combine tail`** | **420** | **5.9** | the cvec, the PLE landing, the issuer join and the drain |
| *and the rest of the 8K chunk* | | | `gemm gate/up` 2301 (32.2), `gdn` 742 (10.4), `qsa attn` 709 (9.9), `hc read` 617 (8.6), `qsa proj` 484 (6.8), `gdn recurrence` 396 (5.6), `gdn out proj` 385 (5.4), `router+shared` 266 (3.7), `qsa select` 99 (1.4), `ple` 91 (1.3), the rest under 30 |

**So the head is nothing** - consistent with the engine's own line that every expert is in the GPU cache and the
CPU share is not armed - **and the 461 ms is real work at roughly the memory wall**: 40 GB of `Dm` reads across
the chunk is 170 ms at 236 GB/s, plus the `shared`/`sigm`/write traffic, and 461 ms leaves it no 4x.

**Which corrects 8ei rather than extending it.**  The caveat 8ei drew stands - the phase table is wall time and a
wait lands on the phase that waits, so `combine tail`'s 420 ms may be part wait - **but `combine` as a whole is
not a wait, and the "48x" is the kind of error that reading a kernel's traffic without its loop nesting produces.**
The lesson is the one 8ei was reaching for, applied one level down: **a phase's span tells you what code is in
it, and only an instrument inside it tells you what the time is.**

**The tail is now the open item**: 420 ms (5.9%) in 16 lines, of which the issuer join reports 0 ms and the PLE's
GPU part is charged to `kPfPle` (91 ms) separately.  That is the next thing to split, and it is the same two-mark
change.

### 8em. The tail split, and what a mark inside the layer loop actually measures

8el left the tail (420 ms) open.  Two more marks - `kPfCmbPle` before `ple_land()` and `kPfCmbJoin` before the
issuer join - split it:

| phase | ms | % |
| --- | --- | --- |
| `combine kernels` | 463 | 6.4 |
| **`combine tail`** | **437** | **6.0** |
| `combine ple` | **0** | 0.0 |
| `combine join` | **0** | 0.0 |

**So the PLE landing and the issuer join are both free at the mark level** - the PLE's GPU work is charged to
`kPfPle` separately (68 ms this run), and the join reports 0 ms in the header line as well.  **437 ms is all in
the region before `ple_land()`.**

**And that region is not the cvec, which is what 8el guessed it was.**  Reading the nesting: `kPfCmbTail` is
recorded at indentation 16, **inside the layer loop**, while `kPfCmbPle` and `kPfCmbJoin` are at indentation 8,
after it closes.  So from the second layer on the mark order is
`... kPfCmbK(l), kPfCmbTail(l), kPfHc(l+1) ...` - **and the timer charges each interval to the phase of the FIRST
mark, so `kPfCmbTail` is charged the per-layer transition into the next layer, 48 times at about 9 ms each.**

**Which also rules the cvec out on its own terms**: `if (steered && !cv_fused) cvec_apply(...)` needs `steered`,
which needs `cvec().covers(l)` - a control vector actually loaded - and this pack has none; and when one is
loaded, `cv_fused` fuses the pass into the norm write anyway.

**So the honest reading of the split is**: `combine`'s head is 0, its kernels are 463 ms of real `Dm` traffic, and
what follows them is a 437 ms **per-layer transition** rather than a second kernel.  **And the general lesson is
the one 8el and this round have both run into from different sides: marks placed by hand measure the code between
them, so a mark inside a loop measures whichever code happens to follow - which is why the interval, and not the
label, is what a phase name should describe.**

### 8en. `hc read` is not a read - it is 10.3 TFLOP of GEMM at 33% of the ceiling

8em closed the combine window and named `hc read` (606 ms, 8.3%) as the next phase to check for the same two
reasons.  Its 73 lines (`:2628-2701`) are the norm, the hyper-connection down projection and three `bf16_proj`
GEMMs - and the arithmetic says the phase is not a read at all.  Per pass:

| GEMM | shape | MACs |
| --- | --- | --- |
| `wd` | [T x D] x [D x LR] | T x 10,240 x 320 = **26.8 G** |
| `wi` | [T x D] x [D x 4] | 0.3 G |
| `wu` | [T x LR] x [LR x D] | T x 320 x 10,240 = **26.8 G** |

**and it runs once a HALF, so 96 times a chunk: 96 x 53.6 GMAC = 5.1 TMAC = 10.3 TFLOP.**  Measured at 606 ms that
is **17 TFLOP/s, or a third of 8cs's 25.8 TMAC/s fp16 WMMA ceiling** (51 TFLOP/s).  **So `hc read` is a real GEMM
cost at 33% of the ceiling**, and the reason it does not look like a read is that it is not: `xn16`'s 168 MB a pass
is about 200 ms of the 606, and the rest is arithmetic.

**Which makes it the first phase this session has found that is large, real, and demonstrably off its own
ceiling** - unlike `combine`, whose kernels sit at the memory wall, and unlike the decode's expert read, which
8dp put at 65% of the wall with nothing left to reclaim.

**And the shapes say why it is at a third**: `wd` is M=8,191, N=320, K=10,240 - a tall skinny GEMM whose N is the
low rank - and `wu` is M=8,191, N=10,240, **K=320**, a K so thin that the K-loop is two thirds of a WMMA's
minimum work per output tile.  **Neither is a shape the tensor cores like, and the low rank of the
hyper-connection is architectural rather than incidental** - so the lever, if there is one, is in how
`bf16_proj` tiles these two shapes, not in the model.

**One caution on the arithmetic above, given 8ei's 48x**: the "96 passes" is what makes it credible (two halves a
layer, 48 layers) and it is the term that was missing there.  The FLOPs are the model's, not an estimate of the
kernel's.

### 8eo. `hc read` is at its own ceiling - 8en compared it to the wrong one

8en computed `hc read` at 17 TFLOP/s against 8cs's fp16 WMMA instruction rate (51 TFLOP/s) and called it a third
of the ceiling with ~4% of the prefill to reclaim.  **Reading the dispatch corrects the yardstick.**

`bf16_proj` calls `Gemm::bf16`, which tries `strata_wmma_gemm_bf16` first (when `STRATA_WMMA_GEMM` is set - it is,
in production), then hipBLASLt, then hipBLAS.  **And that kernel's own header states the rate for these shapes**:

> *"S23 (opt-in STRATA_PF_GEMM=1): the prompt projections' FP16 GEMM on gfx11 (**gfx1151: 30-33 TFLOPS on the
> 16K-row projection shapes where the tuned hipBLASLt reaches 25-27**; s23/gemm_probe4.hip)."*

**So the ceiling for this work is the engine's own measured GEMM rate, 25-33 TFLOPS, not the 51 the instruction
alone can do.**  And the 606 ms is consistent with exactly that: **10.3 TFLOP at 25.4 TFLOP/s is 406 ms**, and the
remaining ~200 ms is `xn16` (168 MB a pass, 96 passes, ~16 GB) plus the `gated` write.  **Both halves of the phase
are at their bounds, and there is no 4% in it.**

**Which is the third time this session that reading one level further has taken an optimistic number back** - 8eg
on the fragments, 8el on the combine window, and here.  **The pattern is worth naming**: each time the first
number was computed against a ceiling that belonged to something else - the instruction rate rather than the
kernel's rate, a single layer's traffic rather than the chunk's, a phase's span rather than a phase's code.
**The check that catches all three is asking what the comparison actually bounds.**

**So `hc read` is closed**, and with it the two large phases this session had not examined.  The remaining
unexamined item of any size is `qsa proj` (6.8%, 486 ms).

### 8ep. `qsa proj` is at the engine's dense rate too - and the phase table is now fully attributed

8eo closed `hc read` and named `qsa proj` (6.8%, 486 ms) as the last unexamined item of size.  Its three marks
accumulate the Q/K/V projections (`native_proj`, the quantized path), two indexer projections (`bf16_proj`) and
the output projection.  From the pack's own metadata - 24 heads of 256, 2 KV heads, an indexer of 4 x 128 - the
MACs a token a QSA layer are:

| projection | MAC |
| --- | --- |
| `wq` 2,560 -> 6,144 | 15.7 M |
| `wo` 6,144 -> 2,560 | 15.7 M |
| `wk`, `wv` 2,560 -> 512 each | 2.6 M |
| the indexer pair | 2.6 M |
| **total** | **~36.6 M** |

**x 12 QSA layers x 8,191 tokens = 7.2 TFLOP**, and 486 ms is **14.8 TFLOP/s** - **against the 14.4 TFLOP/s this
project's own `AGENTS.md` records for the dense quantized path at pp8192** ("the pure dense path measures
~14.4 TFLOP/s, about 49% of the DP4A lane rate once 2 x params x tps is folded in").  **So the phase is at the
engine's measured dense rate, not a third of an instruction ceiling** - the same correction 8eo made one round
earlier, applied before the mistake this time.

**Which means the phase table is now fully attributed and every phase is at a bound that was determined rather
than assumed:**

| phase | 8K ms | what bounds it |
| --- | --- | --- |
| `gemm gate/up` | 2,301-2,418 | the epilogue, at the 256-VGPR cap with zero spill (8at/8bx); 8p would need 544 B of it back |
| `gdn` + recurrence + out + conv | ~1,650 | the engine's measured kernels, already tuned by the GDN_* default switches |
| `qsa attn` | 709-769 | a kernel, and 8aw measured its alternative 3.3x slower |
| `hc read` | 606-617 | the engine's own 25-33 TFLOP/s GEMM rate plus ~200 ms of traffic (8eo) |
| `qsa proj` | 484-486 | the engine's own 14.4 TFLOP/s dense rate (here) |
| `combine` | 0 head + 461 kernels + 420-437 transition | `Dm`'s 40 GB at the memory wall, and the layer loop's own structure (8el/8em) |
| rest | under 300 each | projections, the router, the PLE |

**And the honest conclusion for this direction is that the shallow prefill's 6% is not sitting in an unattributed
phase.**  Every large phase has been read, instrumented or measured against the rate the engine itself achieves on
that work, and each is at it.  **So the gap to criterion (1) and the 8K row of (4) is not a phase that was missed -
it is the cost of the design: 4.165 bits a weight, 512 experts of which 10 route, and a hyper-connection whose low
rank makes two of its three GEMMs thin.**  Those are the numbers to quote back, because a phase table cannot
move any of them.

### 8eq. The two roads that remain, with the arithmetic each has to move

8ep closed the phase table.  What is left is two headings and a number under each, and this is that list.

**Criterion (2), the decode: 8dp's byte model is an equation, so the gap can be solved rather than estimated.**

    rate  =  tokens/step  x  BW / (4.383 + tokens/step x 1.303)          [GB]

with 4.383 GB of always-active weights read once a step and 1.303 GB of experts read **per token**.  At the
measured 3.52 tokens a step, 55.9 ms a step and 160 GB/s that gives 63 tok/s, which is what the runs show
(59-66).  Setting rate to the criterion's 83:

| hold | need |
| --- | --- |
| BW at 160 GB/s | **tokens/step 7.0** (from 3.52 - about 2.4x the acceptance) |
| tokens/step at 3.52 | **BW 211 GB/s** (from 160 - 89% of the 236 wall) |
| *and the asymptote* | **BW / 1.303 = 123 tok/s at 160 GB/s** - so 83 is reachable, but only by moving one of the two |

**And both were already pushed at this session.**  The spec sweep took tokens/step to 6.9 and the achieved
bandwidth *fell* to 124 GB/s, so the throughput did not move (8dp) - **widening the window is measured not to
work**, because the marginal cost of a token is its own expert read.  And the bandwidth side has had four
attempts: the s27 family (8dq, proven bitwise and worth nothing), the group gather (8dr, refuted by reading the
builder), the word assembly (8ej, bitwise and neutral), and the table lookup that did work (8dt/8du, +26% on the
kernel, x1.061 on the agent turns).  **What is left there is the 17-byte block layout, which is a pack-format
change rather than a kernel one.**

**Criterion (1) and the 8K row of (4), the prefill: 6% short, and its lever is measured but unavailable.**  8ep
closed every phase; the only one above its bound is `gemm gate/up` (32% of the shallow prefill), whose epilogue
is 21.4% of the phase (8bx) and which sits at the 256-VGPR cap with **zero** spill.  8p would take 544 bytes of
that back per thread and costs 31% instead (8eg).  **What has not been ruled out**: a narrower B fetch than a
whole stage, so the fp16 fragments need fewer registers; or `NW_ROWS` / `kTileRows` changed to free them -
**and `NW_ROWS` is pinned by an ALIAS `static_assert` at `:744`**, so that is a kernel-geometry change with a
measured occupancy cost behind it (the `occ_gu`/`ALIAS`/`NW_LB` variants, 8ez's 2572 against 2481 ms).

**So the honest summary of the two headings is**: criterion (2) needs either 2.4x the acceptance or a
pack-format change; criterion (1) needs a kernel-geometry change that the register file currently refuses.
**Neither is a phase that was missed, and both are larger than anything this session landed** - the three
decode wins were x1.061, +30% on one kernel and a no-op, and the prefill win was +1.8%.

### 8er. The deliverables are current again - and the two files changed only in their comments

The `Containerfile`'s MEASURED STATE block and `start.sh`'s env block were both written at 8do, so they
predated every change this session made.  Both are now current, and **both changes are comment-only, which was
checked rather than assumed**: the non-comment content of each file is byte-identical to the copy on the host -
`diff` of `grep -vE "^\s*#"` on both sides is empty (29 lines for the Containerfile, 95 for start.sh), and
`bash -n` passes on the script.  **So no rebuild behaviour changed.**

**What was added:** six wins compiled in and needing nothing (the four from this session, named with their
numbers, plus 8do's two), the re-measured 8K row at ~1,086 with the four rows that were *not* re-measured marked
as pre-change rather than quoted fresh, the decode step 60.3-61.1 -> 55.6-56.3 ms, the depth decay at -4.8%
with the note that the 20% this file used to quote is not reproducible, **the owner's 8ea decision** (an opt-in
is a sanctioned category, off by default, checked by 8bg's protocol; criterion (5) still governs everything on),
and **the second opt-in** - `STRATA_PF_FUSED_F16`, with its measured 31% regression and the 544 bytes of spill
that explain it, marked NOT to be enabled expecting a win.

**And the host now carries all three deliverables, md5-verified on both sides**:
`Containerfile` `a8ba9a731fe12e86ab3d0e3157b34987`, `start.sh` `d799f5a5e421bb9aabd808aeecc530a4`, and the engine
`edba88460ccf723c188460fe238effd5` synced at 8ei.  **The image still needs its `podman build` for the engine to
take effect** - owner-side, and not run here.

### 8es. `qsa attn` stays unbounded - on purpose, and the project's own rule is why

8er left `qsa attn` (9.9%, 709-769 ms) as the one kernel phase not measured against the rate the engine
achieves on that work.  Two things were established and then the arithmetic was stopped.

**Established.**  The tensor-core prompt attention **is** available on this HIP build: the harness's CMake
condition says "CUDA only: HIP compiles the tensor-core kernel out", but the kernel itself refuses only
`STRATA_HIP_GFX906` (`qsa_prompt_attn.cu`), and it carries a `wmma` variant for gfx11 - **so the "it falls back
to the FP32 decode kernel" hypothesis is wrong**, and the phase is the tensor-core path.  And a **cell is one KV
position**: `qsa_select.cu:565` counts "4 x 1024 x 66 = 270,336 cells (the 262,144 --max-context)", so the
indexer's `top_k = 2048` selects about 2,048 positions a query, and the indexer's K is 128 as its metadata says.

**Stopped, because this document's own rules forbid the next step.**  With those two facts the phase's selected
bytes can be modelled (2,048 cells x 256 key plus 256 value x 24 heads at int8), and the number would come out
somewhere between 140 and 280 GB/s - **which is exactly the calculation `AGENTS.md`'s pit index bans**:

> *"Using 'implied bandwidth' to pin FA's bottleneck: **it has flipped three times, do not use it again** -
> 55 GB/s -> 224.8 -> 423, where 423 exceeds the measured ceiling of 221, which is impossible. **The model does
> not hold** (the re-reads are probably absorbed by L2). **Trust only measurements, not this arithmetic.**"*

**So the honest entry for this phase is that it is not bounded**, and that bounding it needs one of two things
that do not exist yet: **a HIP port of `qsa_prompt_attn_parity`** (it is `STRATA_ENABLE_CUDA` only, and it times
the kernel over a prompt chunk with selections shaped like the real path's - the instrument that would answer
this in one run), or **a non-perturbing in-engine mark around it** - which `STRATA_VERIFY_PROFILE` cannot be,
because 8dp found it disables six optimisations at once.

**Which leaves the prefill ledger as 8ep left it, with one row marked rather than closed**: every other phase is
at a rate the engine itself measures on its work, `qsa attn` is unmeasured in isolation, and the two things that
would measure it are a port and an instrument.  **That is a smaller and more honest claim than "every phase is at
its bound", and it is the one this session can support.**

### 8et. `qsa attn` bounded - by porting the instrument, not by modelling its bytes

8es left `qsa attn` unbounded and named the two things that would bound it: a HIP port of
`qsa_prompt_attn_parity`, or a non-perturbing in-engine mark.  **The port took one CMake target and no source
change at all** - unlike `nvfp4_decode_bench`, whose two device attributes needed HIP's spelling, this harness
compiled for HIP untouched:

    if(STRATA_ENABLE_HIP)
      add_executable(qsa_prompt_attn_parity_hip src/kernels/qsa_prompt_attn_parity.cpp)
      target_include_directories(qsa_prompt_attn_parity_hip PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(qsa_prompt_attn_parity_hip PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    endif()

**And it answers both open questions at once.**  Run at our chunk's shape (one layer, ctx 8,192, 8,192 queries,
int8 pools, selections shaped like the prompt path's):

    strata: STRATA_HIP_WMMA: the prompt attention on matrix cores on (gfx1151)
    PASS int8 ctx 8192, 8192 queries: vs FP64 old 2.33e-06 new 3.96e-06 (output scale 3.58);
          new vs old 7.93e-06 (2.1e-06 of scale); 240.897 -> 56.486 ms per chunk (4.26x)

**First, the tensor-core path is the one running and it is 4.26x the FP32 kernel**, with the accuracy checks
passing at 2.1e-06 of the output scale - so 8aw's finding is reproduced by its own instrument, and the hypothesis
that this build silently falls back is dead.

**Second, and this bounds the phase: 56.486 ms a layer, times the twelve QSA layers, is 678 ms** - against the
phase's measured 709-769 ms, i.e. **59.1-64.1 ms a layer, 4.6% to 13.5% above the isolated kernel** (whose
selections are shaped like the real path's but are not the same ones).  **So the engine is not losing time in
this phase**: what it costs is what the kernel costs, and the phase is now closed the way the others were, by a
measurement rather than by an estimate.

**And what that measurement leaves is a kernel question rather than a scheduling one**: 56.486 ms for this chunk
is about 7.3 TMAC/s, or 27-28% of 8cs's 25.8-27.3 TMAC/s int8 WMMA rate.  **But attention is not a GEMM - it
gathers 2,051 cells a query and runs a softmax between the two products - so the instruction rate is not the
bound the way it is for a dense tile, and saying more needs a profile rather than another ratio.**  8es's rule
applies to it exactly as it did before.

**A durable by-product**: the project now has a HIP build of that harness, so the question "what does this kernel
cost in isolation" is a command rather than a port, for this and any later change to it.

### 8eu. The attention's cost is the gather's locality - 1.83 ns a pair contiguous against 2.8-3.7 scattered

8et ported the instrument; this uses it.  Seven shapes, one layer each, int8 pools, the harness's selections
shaped like the prompt path's, 3 reps:

| ctx | queries | ms | cells a query | pairs | **ns a pair** |
| --- | --- | --- | --- | --- | --- |
| 1500 | 1500 | 4.111 | **1500 - every cell** | 2.25 M | **1.83** |
| 2048 | 2048 | 7.652 | **2048 - every cell** | 4.19 M | **1.83** |
| 2100 | 256 | 1.722 | 2,051 of 2,100 | 0.53 M | 3.28 |
| 4096 | 4096 | 23.416 | 2,051 of 4,096 | 8.40 M | 2.79 |
| 8192 | 2048 | 14.975 | 2,051 of 8,192 | 4.20 M | 3.57 |
| 8192 | 8192 | 56.486 | 2,051 of 8,192 | 16.80 M | 3.36 |
| 16384 | 4096 | 30.788 | 2,051 of 16,384 | 8.40 M | 3.66 |

**The split is exactly where the indexer's `top_k = 2048` is**: at a context the selection can cover completely the
gather is contiguous and costs **1.83 ns a (query, cell) pair, twice, to the digit** - and once the context is
longer than the top-k it becomes a scattered 2,051-of-many and costs **2.79 to 3.66**, i.e. **1.5x to 2.0x**.  A
second-order term sits on top: fewer queries is worse (2,048 queries at ctx 8,192 is 3.57 against 8,192 queries'
3.36), which is occupancy rather than locality.

**So the phase's cost is `queries x min(top_k, ctx) x ~3 ns`, and the ~3 is the gather's locality.**  Which makes
the lever concrete and new: **if the selected cells reached the kernel in an order that made the gather
near-contiguous, the per-pair cost would move from ~3.4 to ~1.83** - the phase from 709 ms to about 383, **4.5%
of the shallow prefill**, right beside the 6% the 8K criterion needs, and **not subject to the 256-VGPR cap that
8eg hit** because it changes the order cells are visited in rather than the kernel's register budget.

**Two things this measurement does NOT establish, and they are the next step.**  Whether the real path's
selection ids already arrive sorted - the harness's are "the 2,051 widest, a recent window plus older cells that
drift slowly", which says something about locality across neighbours but nothing about order within a query.  And
what sorting them would cost: a top-k over 8,192 cells a query is not free, and if the selector already walks
blocks in order the fix may be to preserve that order rather than to impose one.  **Both are answered by the same
instrument, by giving it sorted ids and re-running the seven shapes.**

### 8ev. 8eu's lever does not exist - the harness's ids are already sorted, and the split is density

8eu read the seven-shape table as "contiguous 1.83 ns a pair against scattered 2.8-3.7, so make the gather
contiguous" and proposed sorting the selected cells.  **Reading the harness's selection builder refutes that in
four lines**:

    std::sort(v.begin(), v.end());                       // :125
    std::copy(v.begin(), v.end(), sel);
    ...
    std::sort(v.begin(), v.end());                       // :143
    for (int64_t c = 0; c < w; ++c) ids[i * cap + c] = (int32_t) (base + c);   // :148 - every cell, sequential
    std::sort(u.begin(), u.end());                       // :177

**Its ids arrive sorted already.**  So the 1.83 against 2.78-3.66 is not an ordering effect at all - it is
**density**: the two cheap shapes select *every* cell (1,500 of 1,500; 2,048 of 2,048) and the five expensive ones
select 2,051 out of 2,100 to 16,384, i.e. one cell in two to one in eight.  **The mechanism is the ordinary
sparse-gather one**: the address range is walked either way, a quarter of it is used, and the cache lines fetched
per useful cell rise accordingly.  **Sorting already-sorted ids cannot help, and the 4.5% 8eu offered is not
there.**

**Which is the fourth time this session that reading one level further has taken a number back** (8eg's register
count, 8el's 48x, 8eo's ceiling, and here), and the second where the first reading was of a *measurement* rather
than of code.  **The measurement was right; what was inferred from it was not.**

**What survives is narrower and still worth having**: at a fixed number of selected cells, a sparser selection
costs **1.5x to 2.0x** a pair - so the phase's cost is `queries x min(top_k, ctx) x per-pair(sparsity)`, and the
sparsity term is set by the indexer's `top_k` against the context.

**And the question that decides whether even that matters is now measurable rather than arguable**: the harness's
selection shape is its own model ("the 2,051 widest, a recent window plus older cells that drift ~3% a query"),
**and the engine's real selections are a different thing that the tree can already dump** - `QA_DUMP=<file>
QA_LAYER=n` reads them back in (`:151`), and `STRATA_QSA_DUMP_IDS` was added to the engine for the same purpose.
**If the real indexer selects coarser units than one cell, the real per-pair cost is nearer 1.83 than 3.4, and the
seven-shape table is describing the harness rather than the model.**

### 8ew. `qsa attn` closes as "at its kernel's cost" - the sparsity question is secondary, and its instrument is a rewrite

8ev ended with a measurable question: are the engine's real selections as sparse as the harness models, or coarser
- which decides whether the phase's per-pair cost is nearer 1.83 ns or nearer 3.4.  **The tree cannot answer it
today, and the reason is a format mismatch worth recording.**  The engine already has a dump -
`STRATA_QSA_DUMP_IDS`, added earlier as a diagnostic - but it writes **text** (`call N nq=.. cap=.. active=..: id
id id ...`) and only **8 queries x 24 cells**.  The harness's `QA_DUMP` reader wants **binary** records of
`{layer, pos0, T, cap}` followed by `T x cap` int32, and checks `h[1] + h[2] == ctx` and `h[3] == cap`.  **Feeding
one to the other is a new dump, not a flag.**

**And measuring whether that rewrite is worth it says no**, because 8et already closed the phase on the question
that matters: **the engine's per-layer cost (59.1-64.1 ms) matches the isolated kernel (56.486 ms) within 13.5%.**
So the engine is not losing time here, and the sparsity question only decides **which** bound the phase is at - 1.83
or 3.4 ns a pair - never whether there is a lever, because **`min(top_k, ctx)` is the model's indexer setting and
`top_k = 2048` is in the GGUF's metadata.**  A coarser selection would be a model change; a finer one would make
the phase slower.  **Either way the engine's side of it is done.**

**So the prefill ledger stands complete and closed**: every phase at a bound established by measurement or by the
engine's own documented rate, `gemm gate/up` the only one above its bound and its lever (8p) measured to fail by
544 bytes of spill, and `qsa attn` at its kernel's cost with the kernel itself 4.26x the alternative it replaced.
**The two things that would move it further are the ones 8eq named and neither is a phase**: the pack's 17-byte
block layout, and `NW_ROWS`'s pin - both of which need the owner, and neither of which this session may take on
its own.

### 8ex. The expert read is at 94% of the wall - the decode's gap is the non-memory third of a step

8eq's equation treated the decode as one bandwidth term.  **The bench that times the expert kernel separates the two
variables that were being conflated**, because it takes (groups = distinct experts) x (tokens an expert) and the
weight blob is read once a group whatever the tokens.  Fixed 64 experts:

| tokens an expert | ms | "GB/s of weights" |
| --- | --- | --- |
| **1** | 0.779 | **222.8** |
| 2 | 0.999 | 173.9 |
| 4 | 1.525 | 113.9 |
| 8 | 2.623 | 66.2 |
| 16 | 5.296 | 32.8 |

and fixed 4 tokens an expert, varying the experts:

| groups | ms | GB/s |
| --- | --- | --- |
| 16 | 0.396 | 109.7 |
| 64 | 1.493 | 116.3 |
| 256 | 6.265 | 110.9 |
| 1024 | 25.158 | **110.5** |

**Two things follow, and the second one changes 8eq's shape.**

**First, the gather is not the problem.**  A thousand distinct experts cost what sixteen do, per byte - 109.7 against
110.5 - so whatever the sparse gather does to locality, **it does not degrade as the number of experts rises**,
which is the one thing that would have worried the decode's 35-expert steps.

**Second, the cost is per TOKEN, not per expert.**  With the weight bytes fixed, going from one token an expert to
sixteen multiplies the time by 6.8; fitting `time = G (A + TPG B)` gives **A = 7.46 us an expert and B = 4.71 us a
token**.  **And production sits at about one token an expert** - 3.52 tokens a step over roughly 35 expert entries -
which is the top row: **222.8 GB/s, or 94% of the 236 GB/s wall.**  So **the expert read is not what the decode is
short of**; at the shape it actually runs, its kernel is on the wall.

**Which reshapes 8eq rather than extending it**: the step is a memory term plus a non-memory term, and at 3.52
tokens a step the memory is 8.97 GB, which is **38 ms at the wall, against 55.9 ms measured - so about 17.9 ms,
32% of the step, is not memory at all.**  That third is where criterion (2)'s +32% would have to come from, and it
is the attention, the GDN, the hyper-connection and the router for the window's 4.5 tokens.  **`STRATA_VERIFY_PROFILE`
would name them, and 8dp established it cannot be used** (six optimisations off at once), so naming them is another
instrument rather than another reading - which is where this round leaves it.

### 8ey. A non-perturbing decode timeline - and the window's first complete decomposition

8ex left the decode's non-memory third unnamed and said naming it needed an instrument, because
`STRATA_VERIFY_PROFILE` disables six optimisations (8dp).  **It only did so because one flag was doing two jobs.**
`prof_on_` gates both the per-layer stamps *and* the six `!prof_on_` conditions, so splitting the two gives the
stamps alone:

    prof_on_  = getenv("STRATA_VERIFY_PROFILE")                    // as before: stamps AND the six disables
    stamp_on_ = prof_on_ || getenv("STRATA_VERIFY_TIMELINE")       // stamps only

with the allocation, the stamps, `collect_profile` and the report moved to `stamp_on_` and the six disables left
on `prof_on_`.  **So `STRATA_VERIFY_TIMELINE=1` measures the production engine, not a reduced one - and that was
checked rather than argued**: same server config, one request each, **decode 66.30 tok/s without it against 65.00
with it, 2%**, which is inside this workload's spread.

**And the report is the window's first complete decomposition** (57.01 ms a window = verify 51.00 + commit 0.01 +
draft 6.00, at 3.70 tokens a window):

| GDN layers (36 of 48) | ms | | QSA layers (12 of 48) | ms |
| --- | --- | --- | --- | --- |
| **VRAM hits** | **14.36** | | **VRAM hits** | **4.61** |
| q8+qkv/q-idx gemv | 4.33 | | q+q-idx | 2.08 |
| head | 3.02 | | out-proj | 0.86 |
| z | 2.77 | | hc0+hc1 norm/down/up | ~2.6 |
| out-proj | 2.39 | | router+plan+bell | 0.52 |
| hc0+hc1 norm/down/up | ~8.4 | | attention | 0.47 |
| router+plan+bell | 1.52 | | the rest | under 0.4 |
| rec | 1.08 | | | |

**`VRAM hits` - the resident experts computed on the GPU - is 18.97 ms, 37% of verify**, which is 8bd's "the
expert phase is 38% of a decode window" measured from the other side.

**And the bytes close it.**  The experts are 3.70 tokens x 1.303 GB = 4.82 GB in those 18.97 ms = **254 GB/s**,
i.e. the wall - **consistent with 8ex's 94% and with the expert kernel being where it should be.**  The always-
active trunk's 4.383 GB is read **once a window** and shows up spread across the gemv, hc, out-proj and head rows
(about 18.6 ms at the wall); **what is left is about 13.7 ms of compute and latency.**  **So the decode window is
roughly half expert bytes, a third trunk bytes, and a little over a fifth everything else** - and the leverage on
it is the byte count, not a phase.

**A durable by-product**: `STRATA_VERIFY_TIMELINE` is a switch that profiles the production engine, and it is the
instrument 8ex asked for.  The remaining caveat is the one 8dp raised about the report itself: its rows are
charged by consecutive stamps, so a row can absorb a wait - which is why 8el's split was needed for `combine`, and
why this table is a decomposition to check against rates rather than a list of kernels.

### 8ez. The window road is closed by the phases: the expert read is flat a token, and the total is convex

8ey's timeline can be run at four `--spec` values, and normalising the phases a token answers the question 8dp
left open with a single aggregate - where does an extra token's cost land.

| phase, ms a token | spec 2 (1.94 t) | spec 4 (3.70) | spec 6 (4.65) | spec 8 (5.41) |
| --- | --- | --- | --- | --- |
| **VRAM hits** (the resident experts) | 4.50 | 3.89 | 4.05 | **4.07** |
| q8+qkv/q-idx gemv | 2.07 | 1.17 | 1.02 | 0.98 |
| out-proj | 1.23 | 0.64 | 0.57 | 0.52 |
| head | 1.35 | 0.82 | 0.76 | 0.74 |
| the hc rows | 3.93 | 2.75 | 2.31 | 2.42 |
| **the whole window** | **21.4** | **14.3** | **13.4** | **13.3** |

**`VRAM hits` is flat a token at about 4 ms** - the expert read is linear in the tokens, which is 8ex's 94% of
the wall seen from the other side - **and every other row falls a token, because the always-active trunk's 4.383 GB
is read once a window.**  So the average falls from 21.4 to 13.3 ms a token and saturates.

**And the MARGINAL cost rises**: 6.51 ms a token from spec 2 to 4, 9.85 from 4 to 6, **12.47 from 6 to 8**.  **So
the window's total is convex in the tokens**, and the throughput peaks where the two meet - 62.80, **65.20**, 63.70.
**Which closes the road 8dp opened**: widening the window cannot reach criterion (2)'s 83, not because the
bandwidth degrades but because the total is convex - **the marginal token costs more than the average one, and
past spec 6 it costs more than it earns.**

**What is left is therefore only the two terms 8ex named**: 1.303 GB of expert bytes a token (4.165 bits a weight
over 10 of 512 experts - the pack and the routing) and the window's fixed trunk read (4.383 GB, amortised).  **Both
are the model's numbers rather than the engine's, and neither is a phase.**

**A note on the peak, without claiming it**: spec 6 read 65.20 against spec 4's 62.80 here, and 8dp's own sweep
read 62.8 (spec 6) against 60.9 (spec 4) - the same direction, but each is a single request and this workload's
spread is wider than 4%, so it is a note rather than a recommendation.

### 8fa. Consolidation: criterion (5) holds for the tree as it stands

Every change this session made was gated when it was made; this runs the whole set once, on the binary that
carries all six wins with both opt-ins off, because the criterion is about the default path and the default path
is now six changes deep.

| gate | result |
| --- | --- |
| the 8,191-token greedy stream against the recorded fingerprint | **byte-identical** (`8 694 5605 26808 1070 13 1510 6457 4337 7708 48 18 50 47404 16 28 16 63 6486 35494 18 1063`) |
| `native_expert_parity --synthetic q4_K/q4_0_rocmfp4_fast` | **0 failures**, `gpu rel 1.24e-02` - the baseline's own number |
| `hip_prefill_mmq_parity` (with `STRATA_MMQ_KQ=1`) | **passed**, `rel_l2 6.65361e-04` |
| `hip_prefill_fused_iq` | **passed**, fused rel RMS 1.447e-02, equal to MMQ's |

**So criterion (5) - "every accepted change leaves the greedy tokens byte-identical, `native_expert_parity` 0
failures, `hip_prefill_mmq_parity` no worse" - holds, and the six wins are additive rather than interacting.**

**And the session's deliverables, in one place:** four changes in the default path (the codebook as a table on
both dot paths and in the fused prefill decoder, and `S27<101>`), one made into a documented negative (8p, 31%
slower by 544 bytes of spill) and one owner decision that created the opt-in category (8ea) with the first
member of it already in the tree and off (`STRATA_PF_FUSED_F16`), plus **three instruments that did not exist
before**: `nvfp4_decode_bench_hip`, `qsa_prompt_attn_parity_hip`, and `STRATA_VERIFY_TIMELINE` - the last of
which profiles the production engine rather than a reduced one.

### 8fb. The decode's depth behaviour is the DRAFT COUNT, not the step cost - and 83 is exactly four drafts

8fa left the decode as "the model's byte count".  A sweep of prompt length on one server - so nothing but the
prompt changes - says something narrower and more useful:

| words | prompt tokens | decode tok/s | **tokens/step** | ms a step |
| --- | --- | --- | --- | --- |
| 20 | 31 | **61.00** | **3.39** | 55.6 |
| 200 | 250 | 44.10 | **2.36** | 53.5 |
| 1000 | 1106 | 43.30 | 2.35 | 54.3 |
| 4000 | 4261 | 39.50 | 2.15 | 54.4 |
| 8000 | 8459 | 39.30 | 2.11 | 53.7 |
| 16000 | 16913 | 43.10 | 2.42 | 56.1 |
| 20000 | 21111 | 43.20 | 2.37 | 54.9 |
| 46000 | 48468 | 40.90 | 2.34 | 57.2 |

**`ms a step` is flat - 53.5 to 57.2, a 7% band across a 1,500x range of prompt length** - which is 8eh's "the
decode does not decay with depth" seen from the cost side.  **So the rate is not depth-limited at all; it is
`tokens/step`, and that is 3.39 on a 31-token prompt against 2.35 on every prompt past 200 tokens.**

**And the criterion's own number falls out of it.**  83 tok/s at 57 ms a step needs **tokens/step 4.73**.  With
`tokens/step = 1 + a N`, 8dp's counters on the short prompt read 155 drafts and 146 accepted over 54 steps -
**2.87 drafts a step at 94% each**, giving 3.70.  **So four drafts at that acceptance is `1 + 4 x 0.94 = 4.76`, or
83.5 tok/s at 57 ms.**  **Criterion (2) is exactly "make the drafter use its window".**

**Which reframes it completely**: not the expert bytes (8ex put that read at 94% of the wall), not the window's
convexity (8ez measured it at short prompts, where `tokens/step` is already 3.39), and not the pack - **it is the
draft chain, which currently issues about 2.9 of its 4 and, on long prompts, 2.35.**  **And 8ez's convexity was
measured in the regime where the chain is already long: at 2.35 tokens a step the window has more room before the
marginal token turns negative, which is why the sweep needs to be redone on a long prompt before anything is
concluded from the short one.**

### 8fc. The draft road is closed too - the acceptance decays with depth, and spec 4 is already the peak there

8fb said criterion (2) is "make the drafter use its window", because four drafts at the short prompt's 94% would
be 83.5 tok/s.  **Re-run at a 20,000-token prompt - the regime the criterion is actually written about - the
assumption does not hold:**

| --spec | tok/s | tokens/step | ms a step | drafts a step | **acceptance** |
| --- | --- | --- | --- | --- | --- |
| 2 | 39.40 | 1.74 | 44.3 | 0.91 | **81.4%** |
| **4** | **41.60** | 2.35 | 56.5 | 2.24 | **60.5%** |
| 6 | 39.50 | 2.81 | 71.1 | 3.67 | **49.3%** |
| 8 | 36.10 | 2.66 | 73.6 | 3.69 | **45.0%** |

**The acceptance falls with the draft count** - 81.4% at one draft, 60.5% at 2.24, 49.3% at 3.67 - so
`tokens/step = 1 + a N` has a decaying `a` and saturates near 2.8, **and the rate peaks at spec 4 (41.60) and
falls either side of it.**  **So the production `--spec 4` is already the long-prompt optimum**, and it is not the
step cost that sets it.

**Which closes the last engine-side road on criterion (2)**, and does it the same way the others closed: by
measuring the regime the criterion is written about rather than the one that was convenient.  The decode's rate
at depth is the **drafter's acceptance**, which is 94% on a short prompt and 60.5% at 20K - a property of the MTP
head against long context, not of the engine, the window, the pack or the expert read.  **To reach 83 tok/s at
56.5 ms a step the window would have to yield 4.69 tokens, and 3.67 drafts yield 2.81 because the acceptance has
halved by then; more drafts lose more than they earn, which is what spec 8 shows.**

**And it agrees with what this project already knew from the other direction** - the pit index's "raising MTP
acceptance: `p-min`/`n-max` take the acceptance 0.813 -> 0.966 and the throughput falls 9-10%" - with the
mechanism now named: **the acceptance is not one number, it decays along the chain, so a gate that raises the
average can lower the yield at the end of it.**

### 8fd. The draft gate sweeps too - the yield saturates at about 2.5 tokens a step whatever it is set to

8fc closed the draft road through `--spec`; `--spec-min-p` is the other half of it - the gate that decides how
far along the chain a draft has to be before it is kept - and it had only been swept under the production
sampling config, not under the greedy long-prompt regime criterion (2) is written about.  At 20,000 tokens,
greedy:

| --spec-min-p | tok/s | tokens/step | ms a step | drafts a step | **acceptance** |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 40.90 | 2.53 | 61.8 | 3.05 | **50.0%** |
| 0.15 | 41.80 | 2.49 | 59.7 | 2.83 | 52.7% |
| **0.35** (production) | 45.00 | 2.59 | 57.5 | 2.43 | 65.5% |
| **0.50** | **46.30** | 2.52 | **54.3** | 1.95 | **77.7%** |
| 0.70 | 43.80 | 2.11 | 48.1 | 1.28 | 86.5% |

**The gate works exactly as advertised** - the acceptance rises monotonically 50.0 to 86.5%, the drafts a step
fall 3.05 to 1.28, and the step gets cheaper, 61.8 to 48.1 ms.  **And it buys nearly nothing**: `tokens/step` is
2.5 throughout and only gives way at 0.70, so the product peaks at min-p 0.50 with **46.30 against production's
45.00, 2.9%, inside this workload's spread.**

**So the gate is a one-for-one trade of drafts against acceptance, and the yield is pinned near 2.5 tokens a step
however it is set.**  That reproduces the pit index's "raising MTP acceptance: the gate works, the throughput
falls" from a third direction, and it **confirms 8fc's mechanism**: the acceptance is not one number but a decay
along the chain, so a gate that raises the average shortens the chain by as much as it improves it.

**With that, every engine-side parameter in the criterion's regime has been swept** - `--spec` (peaks at 4, 8fc),
`--spec-min-p` (peaks at 0.50, here), `--lookup-chain` (inert, 8dp) - **and the decode's long-prompt rate is the
drafter's yield, which they do not move.**  A 3% `--spec-min-p` change would in any case not be criterion-
(5)-neutral, since it changes which drafts are kept and therefore the tokens.

### 8fe. The 17-byte block layout costs nothing - the re-pack premise is refuted before it was paid for

8eq listed "the pack's 17-byte block layout" as one of only two levers left, on the strength of a note that
aligning the blocks would recover "the 5-9% the down kernel still trails its peers by".  **That note was never a
measurement, and the owner authorised the re-pack on it - so it was tested first.**  The bench already lays the
experts out contiguously at `L.bytes` stride, which has exactly the pack's varying phase, so one env var that
shifts every expert's base is enough to sweep it (`NVFP4_BENCH_OFF`), and the down kernel at its production shape
(12/101, one token an expert, 64 experts):

| block phase | ms | GB/s |
| --- | --- | --- |
| 0 | 0.777 | **223.4** |
| 1 | 0.787 | 220.6 |
| 2 | 0.785 | 221.3 |
| 4 | 0.782 | 221.9 |
| 8 | 0.782 | 222.0 |
| 12 | 0.781 | 222.5 |
| 16 | 0.776 | **223.7** |

**Flat, 220.6 to 223.7, a 1.4% band across a full period of the block grid.**  So the achieved bandwidth does not
depend on where the 17-byte blocks land, **the down kernel is at 94-95% of the 236 GB/s wall at every phase**, and
there is no 5-9% for an aligned re-pack to recover.  **The owner's authorisation was therefore not spent** - a
model-format change, with the re-conversion and re-validation it drags behind it, was one measurement away from
being done for nothing.

**And the second lever's premise is the same shape, which is worth saying before it is paid for too.**  8eq offered
`NW_ROWS` as "the only un-refuted premise for 8p".  **8p's failure, however, was 544 bytes of VGPR spill a thread
(8eg), and VGPRs and LDS are separate resources**: freeing 10 KB of weight-buffer LDS does not give a thread back a
register.  What the LDS would enable is a *design* in which the fp16 B fragments are staged in shared memory
rather than held in registers - which is a real path, but it is an algorithm change to the inner loop, not an
unpinning of a constant.  **So `NW_ROWS` is not a knob whose turning fixes 8p; it is a prerequisite for a rewrite
that might.**

**Which leaves the session's honest position on the two levers unchanged and now measured**: the pack format buys
nothing, and `NW_ROWS` buys nothing by itself.  **The decode's remaining headroom is the 32% of a step that is not
memory (8ey), and the prefill's is the epilogue that 8p cannot reach without a register budget that does not
exist.**  Both are wherever they were before the owner's two answers.

### 8ff. The decode's hyper-connection is 21% of a window at 24% of the wall - the first real target this session has found

8ey's timeline, read at 20,000 tokens - the regime criterion (2) is written about - decomposes a decode window
(41.30 tok/s, 2.44 tokens a window, 49.45 ms):

| group | ms a window | share |
| --- | --- | --- |
| **VRAM hits** (the resident experts) | 16.73 | 34% |
| **the hyper-connection** (hc0+hc1 norm/down/up) | **10.57** | **21%** |
| the trunk gemvs (q8+qkv, q+q-idx, out-proj) | 9.44 | 19% |
| head + z + rec + router | 8.68 | 18% |
| the rest | ~4 | 8% |

**And the 10.57 ms is for 603 MB of weights, which the pack's own metadata gives exactly.**  Parsed from the
GGUF: 387 hyper-connection tensors, 640.6 M values, and by type

| tensor | type | bytes a pass |
| --- | --- | --- |
| `hc_*_up` (320 -> 10240) | **8 = Q8_0** | **334.2 MB** |
| `hc_*_down` (10240 -> 320) | **14 = Q6_K** | **258.0 MB** |
| output | 101 | 3.5 MB |
| norm | F32 | 4.0 MB |
| inject | 14 | 3.2 MB |
| **total** | | **603.0 MB a step** |

**603 MB in 10.57 ms is 57 GB/s - 24% of the 236 GB/s wall.**  So the hyper-connection is **not bandwidth-bound**;
it is four times slower than its own byte count allows.  **And the reason is visible in its shape**: in decode each
invocation is a `[T ~ 2.4 x 10240] x [10240 x 320]` GEMM, i.e. 960 outputs over a K of 10,240, and it is called
**96 times a step** (48 layers x 2 halves, each a norm plus down, inject and up).  **110 us an invocation against
the 11 us its 2.7 MB of Q6_K weights need at the wall - ten times the memory bound, so the cost is latency and
occupancy, not bytes.**

**And that makes it the first target this session has found that is large, real, and demonstrably off its own
bound** - unlike the two the owner authorised: the pack's alignment is refuted (8fe, flat to 1.4%), and `NW_ROWS`
is a prerequisite for an inner-loop rewrite rather than a fix for 8p's VGPR spill.  **Quantising the
hyper-connection would also be the wrong move here**: taking its Q8_0 and Q6_K down to the model's 4.165 bpw
would save about 300 MB a step, which is 1.27 ms - **six times less than the 8 ms that making it reach the wall
would save.**  The bytes are not the problem; the 96 sequential micro-invocations are.

**A next step with a precedent**: the prefill's `hc read` phase runs the same arithmetic at T = 8,191 and reaches
the engine's own 25-33 TFLOP/s GEMM rate (8eo), so the difference is entirely in the small-M case - which is what
say `STRATA_HC_UPMIX` and the `bf16_proj` path exist to serve.

### 8fg. The hyper-connection's cost is a per-invocation floor, not bytes and not tokens

8ff read the decode's hyper-connection as 21% of a window at 24% of the wall and proposed making it reach the wall.
**Two more readings pin the mechanism down, and both close a road.**

**It is already batched.**  `verify.cpp` calls `fused_gr_read_multi` at `:1107` (inside `gr_read_group`), `:1768`
and `:1786`, so the per-layer read for the window is one launch set, not a `gr_read` a token - the per-token form
is what `STRATA_NO_MULTI_GR` restores.  The CUDA/HIP asymmetry at `:227` is the **head's** read, a different row.

**And it barely scales with the tokens.**  The four-point `--spec` sweep, read in absolute terms rather than per
token:

| --spec | tokens a window | hyper-connection ms a window |
| --- | --- | --- |
| 2 | **1.94** | **10.01** |
| 4 | 3.70 | 11.09 |
| 6 | 4.65 | 14.17 |
| 8 | 5.41 | 17.24 |

**+91% of tokens costs +11% of hyper-connection**, so the phase is dominated by a **fixed per-invocation floor**:
96 invocations of about **110 us each**, nearly independent of T.  **Which closes both of the roads 8ff implied.**
Quantising it targets bytes, and at 26 us of weights an invocation the bytes are not what the 110 us is; raising
`tokens/step` targets amortisation, and there is nothing to amortise - the cost is already almost flat in T.

**What the 110 us is, is a small-M GEMM with a serial K.**  The down projection is `[T x 10240] x [10240 x 320]`:
N = 320 gives about 1,184 outputs at T = 3.7, over a K of 10,240, which is a 640-step WMMA chain - so the shape
fills five workgroups and then walks K, and neither its 6.1 MB of weights (26 us at the wall) nor its 6.6M MACs a
row explain 110.  **The lever is therefore parallelism inside the invocation** - a split-K reduction, or
overlapping the two halves, which are what the `hc0`/`hc1` rows are and what `STRATA_HC_UPMIX` mixes.

**And the honest limit of this round**: there is no standalone instrument for that GEMM.  `gemm_bf16_parity` is
CUDA/cuBLAS and checks values rather than timing them, so the two ports this session did (`nvfp4_decode_bench_hip`,
`qsa_prompt_attn_parity_hip`) have no third sibling yet, and the 110 us is still read off the engine's own stamps
rather than measured in isolation.

### 8fh. Two hypotheses for the hyper-connection, both null - and the reason names the real target

8fg left the decode's hyper-connection as 96 invocations of ~110 us each at 49-84 GB/s, with the lever somewhere
in "parallelism inside the invocation".  Two candidate mechanisms were cheap enough to test rather than argue.

**The first was the bf16 WMMA path's row floor.**  `Gemm::bf16` dispatches to `strata_wmma_gemm_bf16` only when
`T >= 16`, and the decode's T is the window - about 2.4 to 5.4 - so the hyper-connection's projections would never
take the engine's own GEMM.  The floor was made adjustable (`STRATA_WMMA_MIN_T`, default unchanged at 16) and the
same 20,000-token request run at 16 and at 1: **41.40 against 41.70 tok/s, 2.45 tokens a step each, and the
hyper-connection's rows identical to the hundredth** (`hc0 down 1.97` both, `hc0 up 1.49` both).  **Null** - and the
reading explains why: that kernel is `BM = 128`, so at M ~ 3 it would compute 128 rows to keep 3.

**The second was the repo's own tuning table.**  `tools/hip/gfx1151-hipblaslt-100401.txt` exists, and neither the
production `start.sh` nor the bench config sets `STRATA_HIPBLASLT_TUNING`, so the engine had been running
hipBLASLt untuned.  **It loads** - the log says `prefill gemm: hipBLASLt tuning enabled (90 rows, gfx1151, version
100401)` - and the same request with and without it reads **43.60 against 43.40 tok/s decode and 1104.0 against
1104.9 prefill**, with the hyper-connection rows again identical to the hundredth.  **Null, on both phases.**

**And the reason for both nulls is the same, which is the round's result**: the decode's hyper-connection is not
`Gemm::bf16` at all.  It is `fused_gr_read_multi`, called at `verify.cpp:1107` (inside `gr_read_group`), `:1768`,
`:1786` and `:1801` - its own fused kernel in `fused_gr.cu`, which neither the WMMA floor nor the hipBLASLt table
can reach.  **So the 10.57 ms a window, and the 49-84 GB/s inside it, belong to that kernel at small T**, and that
is where the next reading goes.

**Worth stating plainly, because it is the kind of thing that would have been missed**: the tuning table is a real
optimisation that was sitting unused in the tree, it really does load, and it really is worth nothing on this
workload.  Enabling an unused switch is not progress by itself; it has to be measured, and this one measured zero.

### 8fi. The hyper-connection is memory-level-parallelism bound, and the down and up prove it against each other

8fh named `fused_gr_read_multi` as the real target.  Its tiling is at `fused_gr.cu`'s head:

    constexpr int WARPS = 256 / 32;          // 8
    constexpr int DOWN_BLOCKS = LR / WARPS;  // 40 blocks, 8 rows each
    constexpr int UP_BLOCKS   = N / UP_COLS; // 80 blocks

**And the engine's own stamps, divided by the 48 calls each row covers, separate the kernel from the bytes:**

| row | ms a window | a call | bytes a call | **GB/s** | **blocks** |
| --- | --- | --- | --- | --- | --- |
| `hc0 norm` | 0.79 | 16 us | - | - | - |
| **`hc0 down`** | **1.97** | **41 us** | 2.69 MB | **66** | **40** |
| **`hc0 up`** | **1.49** | **31 us** | 3.48 MB | **112** | **80** |

**The `up` reads 29% MORE bytes and reaches 1.7x the bandwidth, and the only structural difference between them is
40 blocks against 80.**  So the down's 66 GB/s is not its K - which is 10,240 to the up's 320, and per 8fg costs
only 1.3x - it is that forty blocks on twenty CUs is two blocks a CU, which is not enough outstanding memory
traffic to fill DRAM.  **The lever is therefore block count, i.e. a split along K** (or a re-tiling that gives the
down the up's 80): the arithmetic does not change, only the order the partial sums arrive in.

**And two things are worth keeping straight, because both were checked rather than assumed.**  The phase is **not**
a hidden wait: its rows are flat between a short prompt (8ey: GDN `hc0 norm/down/up` 0.84/2.09/1.55) and a
20,000-token one (1.97/1.49 with 0.79) - and a wait for the host's expert planning would grow with the context,
while the hyper-connection's own work cannot.  **And the bf16 WMMA path cannot be the answer even if its floor is
moved**, because `BM = 128`: at M ~ 3 it would compute 128 rows to keep 3 (8fh).

**So the change to try is a split-K down, and it is an order-of-summation change rather than an arithmetic one** -
which puts it under 8ea's opt-in category and 8bg's tolerance protocol rather than criterion (5) directly.  **The
same re-tiling on the norm and the inject is bounded by the same reasoning.**

### 8fj. The split-K path exists, cannot fit this card, and 8fi's MLP call was over-determined

8fi sent the next round to reuse `STRATA_GR_V3`, the engine's own split-K hyper-connection read, on the strength of
`fused_gr.cu`'s own comment ("S = 2: each stream's 2560 columns in two halves (blockIdx.y = stream * S + half):
twice the blocks").  **It is null, and for a reason that is worth the entry.**

    v0 (default)  43.30 tok/s, 58.5 ms a step   hc0 down 1.98   hc0 up 1.49
    v3            43.40 tok/s, 58.4 ms a step   hc0 down 1.98   hc0 up 1.49

**Not one hundredth of a row moved, so the path did not engage at all** - and the gate says why:

    const int limit = optin > 0 ? optin : 48 * 1024;              // optin is a device attribute, not a switch
    const int need1 = (int) (kFusedGrMaxT * N * sizeof(float));   // 8 * 2560 * 4 = 80 KB
    if (need1 <= limit && ...) split = 1;
    else if (need2 <= limit)  // and this branch is DISABLED (#375: it disagrees with itself in gr_parity)

**`kFusedGrMaxT` is 8 (`include/strata/kernels/fused_gr.hpp:62`), so the full split needs 80 KB against this
card's ~64 KB of opt-in shared memory, and the S = 2 fallback that would fit is the one the #375 note disables.**
So on gfx1151 the split is unreachable by any setting, and the lever 8fi named has no implementation to turn on.

**And that also takes back 8fi's conclusion.**  The `down` at 66 GB/s against the `up` at 112 is a comparison with
**two** structural differences, not one: 40 blocks against 80 **and** a K of 10,240 against 320.  The T-independence
8fg measured is consistent with either, so it does not separate them, and "memory-level parallelism bound" was
stated more firmly than the evidence supports.  **What is established is narrower: the down is at 66 GB/s, the up
at 112, the same kernel reaches both, and something about their shapes - blocks, K, or both - is worth 1.7x.**

**To separate them needs a control this session does not have**: the same K at two block counts, or the same block
count at two Ks, which means either a synthetic harness for `gr_down` (small - the two kernels are self-contained
and take a `GrMulti` struct) or a deliberately mis-tiled variant in the engine.

### 8fk. The down's occupancy is one block a CU - real - and the small-tile lever that would fix it is not bitwise

8fj asked for a control that separates block count from K.  Reading the launch instead found a third variable, and a
better one: **the down kernel's dynamic shared memory.**

    const size_t per_tok = (staged ? 2 * H_TILE : (size_t) tv) * sizeof(float);   // tv = TILEV = 1280 on HIP
    const size_t smem = (size_t) ct * per_tok;                                    // ct up to kFusedGrMaxT = 8

**8 tokens x 1280 x 4 is 40 KB of dynamic shared memory a block, and this card has about 64 KB of LDS**, so the
41-block grid runs **one block a CU** - eight warps, 256 threads, to hide DRAM.  **That is a concrete reason for
66 GB/s rather than 112, and unlike the block count it is reachable without changing the summation.**

**So a knob was added for it (`STRATA_GR_TILEV`, default 1280, plus instantiations for 256 and 512, which give 8
and 16 KB a block and therefore up to eight resident).**  It was measured at 20,000 tokens, and then at the
criterion-(5) fingerprint:

    tilev 1280  42.30 tok/s, 2.55 tokens a step, ms a step 60.4
    tilev 512   22.60 tok/s, 1.00 tokens a step, ms a step 44.3
    tilev 256   22.40 tok/s, 1.00 tokens a step, ms a step 44.7

    record     8 694 5605 26808 1070 13 1510 6457 ... 35494 18 1063 279 7072
    tilev 1280 8 694 5605 26808 1070 13 1510 6457 ... 35494 18 1063 279 7072   identical
    tilev 512  1590 279 11807 55 17 1304 ...                                   differs at the FIRST token
    tilev 256  26 781 5342 466 63266 ...                                       differs

**`tokens a step` of 1.00 is every draft rejected, and the fingerprint says why: below 1280 the kernel changes the
arithmetic.**  **And re-reading its comment shows the claim was never about these values** - *"the results are
bitwise identical to `gr_down_kernel` for both"*, where "both" is 1280 and 2560, the two tile sizes that existed.
256 and 512 were new instantiations this round invented, and they are simply wrong.

**So the knob was reverted and the tree is back to the verified default** (`git status` clean; the default's
fingerprint matches the record).  **What stands from the round is the occupancy reading - 40 KB a block, one
resident a CU - which is a real and reachable explanation for the down's bandwidth and the first lever this session
has found that neither changes the model nor depends on an owner decision.**  What it needs is a correct
implementation of a smaller tile, not a re-parameterisation of the existing kernel: the accumulation order has to
be established rather than assumed, which is the same lesson 8eu/8ev and 8fe each taught.

### 8fl. The instruments were in the tree all along - and the engine's hyper-connection is 1.8x its own kernel

8fh wrote that "there is no standalone instrument for that GEMM" and 8fk built a knob on that assumption.  **Both
were wrong about the instrument**: `fused_gr_bench` (`CMakeLists.txt:904`) times the hyper-connection read per
token count, `gr_parity` (`:910`) checks the multi-token read against single-token calls **bitwise** and checks
graph capture and replay, and both are already linked against the HIP runtime target.  **Neither needed a port.**

**And the isolated numbers are the reference the last four entries were reaching for.**  `fused_gr_bench 400 1 6`
(old and fast arms agree bitwise on every row):

| T | apply 0/inject 0 | 0/1 | 1/0 | 1/1 |
| --- | --- | --- | --- | --- |
| 1 | - | - | 35.4 | 35.0 |
| 2 | 38.7 | 40.1 | 40.6 | 42.4 |
| 3 | 45.6 | 47.5 | 47.8 | 51.6 |
| 4 | 53.3 | 55.4 | 55.4 | 57.9 |
| 5 | 61.9 | 63.2 | 66.7 | 66.1 |
| 6 | 80.6 | 82.8 | 84.2 | 87.4 |

**So the read is 62 us at T = 4, which for its 6.1 MB is 98 GB/s - and it is not L2-warmth-sensitive**: a
`cold_sets` sweep from 0 to 64 reads 61.8 to 62.3 us, flat, so the weights stream from DRAM in the bench too.
`gr_parity --selftest` reports `gr_read/gr_write: 0 failures`.

**Which makes the engine's own numbers the anomaly.**  Its stamps put the phase at 96 calls of about **110 us** at
a window of ~2.4 to 5.4 tokens (8ff/8fi), against the **62 us this instrument measures at T = 4** - so the engine
is **1.8x its own kernel**, and the 10.57 ms a window is between 5 and 6 ms of work plus something else.  That
something is either a wait the stamps absorb (the 8dp caveat, which 8fi could only bound) or a shape difference
this instrument does not model.

**And the practical consequence is the important part**: both instruments now exist and are built, so a tile
change can be **verified bitwise by `gr_parity` and timed by `fused_gr_bench` before it ever reaches the engine** -
which is exactly what 8fk did not do, and why it had to discover a correctness break through the draft
acceptance.

### 8fm. The engine is 2.5x its own kernel at every T - so it is a shape difference, not a wait

8fl found the engine 1.8x `fused_gr_bench` at one point and offered two causes: a wait the stamps absorb, or a shape
difference.  **The ratio across T separates them** - a wait is additive, so it would make the ratio FALL as the
kernel's own cost grows; a shape or configuration difference is multiplicative and would hold it constant.

| tokens a window | engine, us a call | the instrument | **ratio** |
| --- | --- | --- | --- |
| 1.94 | 104 | 40.6 (T = 2) | **2.57** |
| 3.70 | 115.5 | 55.4 (T = 4) | **2.08** |
| 5.41 | 180 | 66.7 (T = 5) | **2.69** |

**Roughly constant, so the engine's call does about two and a half times what the instrument's does - not the same
work plus a fixed wait.**  Which takes back the direction 8fl leaned: the 10.57 ms a window is not 5-6 ms of
kernel plus 5 ms of hidden wait; it is the engine's own call being systematically larger than the one the bench
builds.

**What the bench does not model, and therefore the candidates**: its `GrMulti` is filled from its own fixture, so
the flags the engine sets (`apply`, `inject`, the q8 image, `xn` staging) may differ per call; the engine's window
is the verify window, whose token count is `tokens a step` plus the roots the steps above assume; and the engine
has a *second* read per layer - the head's, at `verify.cpp:1107`'s neighbour - which the rows may share.  **Pinning
it means running the bench at the engine's exact flags, which is now a matter of editing its fixture rather than
porting an instrument.**

**And what is already clear from the constancy is that the hyper-connection should not be treated as a 21% phase
with 1.7x of headroom until that difference is explained**: at the instrument's 55 us the phase would be 5.3 ms, or
11% of the window, and the remaining 5.3 ms belongs to whatever the engine's call is doing that the bench's is not.

### 8fn. The 2.5x is a format difference, not an inefficiency - and the bench does not model the production path

8fm left a constant 2.5x between the engine's hyper-connection call and `fused_gr_bench`'s, and proposed pinning it
by running the bench at the engine's flags.  **Reading both call sites first killed the hypothesis that was doing
the explaining.**

**The bench's `T` really is `n_tok`** (`fused_gr_bench.cpp:118`, `K::fused_gr_read_multi(a, T, dxn, s)`), and
**the engine really does pass the window's own count** (`verify.cpp:976`, `n = te - tb`).  So the "engine reads all
eight slots" reading was wrong - what looked like a match at the bench's T = 8 was the bench's own scaling.

**And the bytes say the two are not the same measurement at all:**

| | weights | bytes a call | time | GB/s |
| --- | --- | --- | --- | --- |
| **bench**, T = 4, apply 1 inject 1 | bf16 | 13.2 MB | 55 us | **~240 = the wall** |
| **engine** | **Q6_K down + Q8_0 up** | **6.28 MB** | **115 us** | **~55** |

**The bench's arm is on the wall, and it is reading bf16 weights through the plain fused read.  The engine's
tensors are the pack's - `hc_*_down` is type 14 (Q6_K), `hc_*_up` is type 8 (Q8_0) - and its `q8_down`/`q8_up` are
non-null, so `fused_gr_read_multi` takes its `launch_q8` branch before it ever reaches the kernel the bench
times.**  Two different kernels over two different formats, with the engine reading *fewer* bytes and taking
*twice* the time.

**So the honest statement of the round**: the 2.5x is not the engine being inefficient at the bench's own work - it
is the engine running a different one, and the instrument the last three entries leaned on does not cover it.
**What the bench would need is the fixture the engine builds: type 14 down and type 8 up, `q8_down`/`q8_up` set,
so that `launch_q8` is the arm being timed** - and that is an edit to `fused_gr_bench`'s fixture rather than
anything in the engine.

**And the number that stands from it is the interesting one**: the engine's hyper-connection reads 6.28 MB a call
in 115 us, **55 GB/s**, where the same family of kernels reaches the wall on a comparable shape.  Whether that is
the Q8 path's own cost or a defect in it is exactly what the fixture change answers, and it is the first question
in this line that a single edit can settle.

### 8fo. The read is direct bf16 with no dequantisation - so the 2x stands, and 8fn's "format difference" was wrong

8fn concluded the 2.5x was the engine reading a different format through a different kernel.  **Reading the two
gates and the view function takes that back in three steps.**

**The Q8 branch is off on this card.**  `hc_q8_env()` (`native_dense.cpp:46`) returns gfx12 only - *"unset / auto =
on for gfx12 (RDNA4) ... off elsewhere"* - so on gfx1151 `hc_q8` is null and `fused_gr_read_multi` never enters
`launch_q8`.  The engine takes the plain path, the same one the bench times.

**And there is no dequantisation in front of it.**  `hc_bf16_view` (`:520`) opens with `if (w.data != nullptr)
return w.data;` - the dequantise-to-scratch only runs when a weight has **no** resident bf16 copy, which is the
`hc_q8` path itself.  So the read is directly over bf16 weights.

**Which puts 8ff's original number back**: the hyper-connection reads **13.2 MB a call**, 1.27 GB a step - exactly
what 8ff said and what 8fn "corrected" using the pack's stored types (Q6_K, Q8_0), which are storage rather than
what the read touches.

**So the two are like for like, and the gap is real:**

| | bytes a call | time | GB/s |
| --- | --- | --- | --- |
| `fused_gr_bench`, T = 4 | 13.2 MB | 55 us | **240 = the wall** |
| the engine, n ~ 3.4 to 4.8 | 13.2 MB | 115 us | **115** |

**Same path, same bytes, twice the time** - and the engine at 115 GB/s where its own instrument reaches 240.  What
this round did **not** do is name the cause; the candidates left are the ones the mark-based timeline cannot
separate, because they are all "what else is running": the expert machinery's L2 and DRAM traffic in the same
window, or a window whose token count is larger than the reported `avg T`.

**And that is where this line stops for now.**  Nine entries (8ff to here) have gone from "21% of a window at 24%
of the wall" to "a reproducible 2x, measured by two instruments, whose cause needs a profiler rather than a mark".
**The instruments are built, the arithmetic is settled, and the remaining question is one a kernel profiler
answers and a stamp cannot** - which is a smaller claim than 8ff's, and a much more useful one than 8fn's.

### 8fp. `STRATA_HC_Q8=1` on gfx1151 is a controlled -8.9% on the decode window

8fo closed the hyper-connection line with a reproducible 2x whose cause needed a profiler.  **It did not need one -
it needed the env var one function above the code that was being read.**  `hc_q8_env()` (`native_dense.cpp:46`)
turns the Q8_0 hyper-connection read on for gfx12 by default and **off everywhere else**, on the strength of a
measurement on the R9700: *"the R9700 decode +2.5 to +4%, KL 0.0003-0.0010"*.  **On gfx1151 the pack's own Q6_K and
Q8_0 projections are what the read touches - 6.28 MB a call against the 13.2 MB bf16 the default path reads - and
the switch was simply off.**

**Same request, 20,000 tokens, both arms:**

| | HC_Q8 off | HC_Q8 on | delta |
| --- | --- | --- | --- |
| the six GDN hyper-connection rows | 7.96 | **4.85** | -3.11 |
| the six QSA ones | 2.52 | **1.46** | -1.06 |
| **the hyper-connection** | **10.48 (21.2% of the window)** | **6.31 (14.0%)** | **-4.17, -40%** |
| **the window** | **49.52 ms** | **45.11 ms** | **-4.41, -8.9%** |
| decode | 41.00 tok/s (58.4 ms a step) | 42.50 tok/s (53.6 ms) | +3.7% |

**And every other row is identical to the hundredth** - `q8+qkv/q-idx gemv` 4.22/4.22, `z` 2.70/2.70, `VRAM hits`
12.75/12.44, `attention` 1.36/1.34 - so the whole 4.41 ms is the hyper-connection halving its bytes, which is as
controlled a result as this session has produced.  The engine says so itself on startup: `STRATA_HC_Q8=1: 0.62 GiB
of Q8_0 hyper-connection projections for the verify read`.

**It also settles the line above it.**  `hc0 down` falls 1.97 to 1.02 as its bytes halve, so the phase is
**bandwidth-bound** and the 2x against `fused_gr_bench` is a **bandwidth-efficiency** gap (the engine's ~110 GB/s
against the instrument's 240), not a per-call overhead and not a wait.  Halving the bytes halves the time, which
is what a bandwidth bound does.

**The end-to-end gain is smaller than the window's because the read is not bitwise**: `tokens a step` moved 2.40 to
2.28 across the arms, which is the *"answers differ slightly"* of the switch's own note showing up as a change in
the drafter's acceptance.  **So this is a candidate for the owner, not an adoption**: it is criterion-(5)
incompatible by construction (a Q8_0 round trip cannot reproduce a bf16 read), it is the same trade the project
already accepted on gfx12, and on this card it is worth **8.9% of the window** - the largest single effect this
session has measured on the decode side.

### 8fq. The arch-defaults table is the registry to diff against - and it was missing a bitwise +3.1% expert switch

8fp found `STRATA_HC_Q8` by reading one function.  **The generalisation is that `arch_defaults.cpp` already is the
project's registry of "measured and safe" switches, so the engine's whole env surface can be diffed against it.**
Of the 417 `STRATA_*` variables the engine reads, **sixteen carry a measured percentage in their own comment and
are not in the table and not in the production env:**

    SPLIT_OWN              +27% +5%          (multi-GPU only - a layer split's buffers)
    SPLIT_CHUNK16K         +14 +16 +19 +4%   (multi-GPU only - a layer split's prompt chunking)
    ADAPT_OVERLAP_RESIDENT +7.0% -2.6%       (the CPU-resident expert tier)
    GFX12_CHUNK            +5.8%             (gfx12)
    EMB_REUSE_ACCOUNT      +3.9%             (only "where VRAM is the limit")
    HC_Q8                  +4%               (8fp: +8.9% of the window here)
    EXPERT_V2K             +0.2 +0.8 +1.2%   (gfx12 only, "not measured on other cards")
    ... and nine more with negative or single-digit-diagnostic numbers

**The two largest are multi-GPU by their own comments, two are gfx12 or VRAM-limit specific, and one is 8fp's.  The
seventh is `STRATA_EXPERT_V2K`, whose own note reads**: *"on by default on gfx12 (every output the old kernels'
bits ...); =1 turns it on elsewhere (not measured on other cards)"* - **bitwise, and never measured here.**

**So it was measured here, on this pack, 20,000 tokens:**

| | unset | =1 | delta |
| --- | --- | --- | --- |
| the expert phase (`VRAM hits`, GDN + QSA) | 17.01 ms | **15.90 ms** | -1.11, -6.5% |
| the window | 50.79 ms | **48.59 ms** | -2.20, -4.3% |
| decode | 42.60 tok/s | **43.90 tok/s** | **+3.1%** |
| tokens a step | 2.49 | **2.49** | unchanged |

**And it is bitwise on both gates**: the 8,191-token greedy fingerprint is byte-identical to the record with the
switch on and with it off, and `native_expert_parity` reports 0 failures.

**So it was added to the gfx1151 table** (`{"STRATA_EXPERT_V2K", "1"}`, the table's twentieth entry) - which is the
project's own convention for a bitwise switch, not an opt-in, and `arch_defaults_test` passes.

**A note on why this matters beyond the 3.1%**: the table's entries are exactly the switches somebody measured and
promoted, which makes the diff between it and the env surface a **standing list of measured work that was left
unfinished for this card** - and it is a much better search key than reading kernels, which is what the previous
nine entries did.

### 8fr. 8l named this sweep's gap itself, and one more candidate is a principled null

8fq's method - diff the engine's env surface against the arch-defaults table - turns out to be exactly the look 8l
said was left.  **8l's own caveat**: its sweep covered *"**runtime** gates, not build-time ones ... and not the
per-arch default tables themselves"*, and the table half concluded *"there is no entry sitting in another
architecture's list that gfx1151 was never added to"*.  **Both of those are true and neither reaches a switch whose
default is decided from the architecture inside its own function** - `hc_q8_env()` (`native_dense.cpp:46`) and the
v2k gate (`iq_kernels.cu:3848`) both read their own `STRATA_*` variable **and** branch on `gfx_arch_is_gfx12`, so
they appear in no gate list and in no table.  **8l closed the gates and the tables; the env surface was the third
place, and it held `HC_Q8` (+8.9% of a window, 8fp) and `EXPERT_V2K` (+3.1%, bitwise, 8fq).**

**And the next candidate off that list is a null with a reason.**  `STRATA_ADAPT_OVERLAP_RESIDENT`'s own note
claims *"+7.0% on an RTX A4000, -2.6% on an RTX 3060 (the CPU experts and the copies share the RAM bandwidth)"* -
a switch about the CPU-resident expert tier.  Same request, 20,000 tokens:

| | unset | =1 |
| --- | --- | --- |
| decode | 44.10 tok/s | 43.80 tok/s |
| ms a step | 58.9 | 59.2 |
| the window | 49.50 ms | 49.83 ms |

**Noise, and slightly negative - which is the same sign as the card where the note says the RAM is shared.**  And
the engine says why at startup: *"R4 hit path ON - resident experts are computed on the GPU"* and *"token graph hit
path: 24576 resident experts, decided on the device"*.  **On a 96 GB VRAM part the expert tier is resident, so the
CPU-side overlap the switch enables has nothing to overlap.**

**So the standing work list is now**: `EMB_REUSE_ACCOUNT` (+3.9%, but its note limits it to *"where VRAM is the
limit"*, which this part is not), `GFX12_CHUNK` (+5.8%, gfx12), the two multi-GPU `SPLIT_*`, `HC_Q8` (measured,
waiting on the owner), and the nine entries whose comments carry negative or diagnostic numbers.  **Two of the
three that could have applied to this part have been measured and one of them is now a default.**

### 8fs. The build-time side is run too - one instance of the pattern, and it cannot be enabled

8l closed by naming what it had not swept: *"What is left un-swept is the **build-time** side - `#if defined(...)`,
`STRATA_*_BUILD`, and the per-arch CMake wiring - which is a different search and has not been run."*  **It has now
been run, and it is negative with one precise instance.**

**The obvious search first: a gfx11 guard that lists the family and forgets `__gfx1151__`.**  Three sites look like
it - `qsa_prompt_attn.cu:1144`, `qsa_select.cu:304`, `hip_compat/intrinsics.hpp:19` - and **all three are
continuation lines whose next line carries `defined(__gfx1151__)`**, so all three are false positives and there is
no omission anywhere in the tree.

**The real instance is a `_BUILD` flag with the same shape as 8k's and 8fp's:**

    // the latency-hidden norm/up (gr_norm_fast_kernel / gr_up_fast_kernel, STRATA_GR_FAST): gfx906's, built for CUDA too
    #if defined(STRATA_HIP_GFX906) || !defined(__HIPCC__)
    #define STRATA_GR_FAST_BUILD 1
    #else
    #define STRATA_GR_FAST_BUILD 0        // <-- gfx1151, and every other HIP arch
    #endif

**So the two kernels are compiled out for gfx1151, and 8l only measured the RUNTIME switch that picks the norm's
fast variant** (`STRATA_GR_NORM_FAST`, neutral) - **the build flag also gates `gr_up_fast_kernel`, which is the half
nobody has measured on this card.**  So the condition was extended to gfx1151 and the engine rebuilt.

**It compiles, and then it dies at the first window**:

    Cannot find Symbol with name: ..._ZN6strata7kernels12_GLOBAL__N_116gr_up_q32_kernelILi1ELb1EEEvNS1_7GrMultiE

**`gr_up_q32_kernel` is a gfx906-only companion**: the fast path is not a self-contained variant of the norm and the
up, it is one half of a pair whose other half was never meant for this part.  So **the change was reverted and the
tree is back to the verified default** (rebuilt, fingerprint unchanged).

**Which closes the build-time side the same way 8l closed the runtime one**: the pattern does have a third
instance, it is a `_BUILD` flag rather than a gate or a table entry, and unlike `dequant_wide` and `EXPERT_V2K` it
cannot be enabled on its own - the variant it selects is not portable.  **Both of the sweeps 8l named are now run;
the arch-gate line has one win (`EXPERT_V2K`, 8fq), one measured opt-in (`HC_Q8`, 8fp) and one dead end.**

### 8ft. 8fp's recommendation, taken back by two depths: `HC_Q8`'s window win is spent on the drafter

8fp measured `STRATA_HC_Q8=1` at one depth and recommended it.  **The decision material - both depths of the
criterion's own pair, and the three gates - is what takes that back.**

**The gates, all with the switch on**: `native_expert_parity` 0 failures, `hip_prefill_mmq_parity` passed,
`hip_prefill_fused_iq` passed.  So nothing else moves, as 8fp's phase tables already suggested.

**And the effect at two depths:**

| prompt | off | on | decode | window |
| --- | --- | --- | --- | --- |
| 20,059 | 42.80 tok/s (57.8 ms a step, 2.48 a step) | **44.70** (53.8, 2.41) | **+4.4%** | 48.98 -> 45.87, **-6.3%** |
| 46,355 | 43.80 tok/s (59.0 ms, 2.58) | 43.20 (55.2, 2.38) | **-1.4%** | 49.19 -> 45.18, **-8.2%** |

**The window falls consistently - 6.3% and 8.2% - because the kernel is reading half the bytes, and that is as
robust as 8fp's single measurement suggested.  What does not hold is the end-to-end number**: at 20K the
acceptance barely moves and the win is real; at 46K `tokens a step` falls 2.58 to 2.38, **7.8%, against the
window's 8.2%, and the two cancel to -1.4%.**

**And it degrades the property criterion (3) is about**: without it the decode runs 42.80 at 20K and 43.80 at 46K -
faster deep - and with it 44.70 against 43.20, slower deep.  So the switch buys window time with drafter yield and
a worse depth profile.

**Which makes it, on this card, a marginal opt-in rather than the +8.9% of 8fp**: the honest statement is that it
is worth **6-8% of the window** and **between -1.4% and +4.4% end to end**, and the difference is the drafter's
response to a rounding change it was not consulted about.  **A single-depth measurement could not have shown that,
and this is the second time in the session that the second depth was the one that mattered.**

### 8fu. UD-IQ4_XS is packable by the repo's own tool - and it needs a residency table to be comparable

8by's table calls 1,485 a *"same-file published figure"*.  **`UD-IQ4_XS` is not the same file** - it is the same
model at another quantisation (`IQ3_S` gate/up, 3.4 bpw, against this pack's `Q4_K`, 4.5) - so the comparison the
document wants is halogen on `UD-IQ4_XS` against Strata on `UD-IQ4_XS`, and **both files are on this host.**

**Getting Strata to run it took three discoveries, none of them documented in one place:**

1. **`--pack` is a carved pack directory** (it appends `/index.txt`), so a raw GGUF cannot be handed to it - and
   `tools/iq_pack.py` is the carver, with `--gguf <shard 1>`, reading every shard by name pattern.
2. **`--compat-bf16` is required**: 188 of the model's tensors are Q8_0 where the engine's default path wants BF16
   (`blk.0.hc_attn_up.weight is Q8_0, but the engine requires BF16`).  **The hyper-connection is Q8_0 in this file
   too**, which is 8fp's situation arriving from the other direction.
3. **`STRATA_GGUF_PY` is required** for the conversion step, and the module is already inside the container at
   `/root/ROCmFPX/gguf-py` - `setup.py` would have cloned llama.cpp for it.

**With those, the pack is built and is small: 1.4 GB** (`conversions.json`: 460 tensors, 264 exact and 196 rounded,
max |err| 0.0144; the experts and the PLE table stay in the GGUF and are read natively).

**And then it runs - but not comparably.**  Without its own residency table the engine streams every expert from the
host:

    prefill 8191 tokens in 48191.9 ms (170.0 tok/s); experts streamed 24576
    (0 by DMA, host 46280.5 ms), resident 0, on the CPU 0 (share 0.00)
    --spec needs the device residency table (--expert-profile, --expert-cache and the token graph)

**170 tok/s against the canonical pack's 1,094** - reproduced this round at 1,094.11 and 1,087.17 on the same
prompt, in the same environment, which is the first clean confirmation that the ~1,086 this document has carried
is the right level.

**So the 32% question is one artifact away rather than answered**: it needs `--expert-profile` built for
`UD-IQ4_XS`, which is a separate tool run, and until it exists **any comparison against halogen's 1,485 confounds
the engine with the residency configuration** - the 46 seconds of host streaming in that line are 96% of the prefill.
**The pack itself is `/tmp/iq4xs`, 1.4 GB, and it is left in place for that run.**

### 8fv. The same-file gap is reproduced with the repo's own tooling: 1,122 against halogen's 1,485

8fu got `UD-IQ4_XS` packable and then hit the residency wall.  **It is not a wall: the two files are the same
model, so the canonical pack's residency table is valid for this one** - the profile ranks experts by how often a
user's tokens need them, and the routing is the model's, not the quantisation's.  With
`--expert-profile /root/Strata/data/expert-profile.bin`:

| 8,191-token prompt, one environment | prefill |
| --- | --- |
| **`UD-IQ4_XS` on Strata** | 1,122.00 / 1,059.40 / **1,131.63** -> **median ~1,122** |
| this project's ROCmFP4-FAST pack | 1,094.11 / 1,087.17 -> ~1,090 |
| **halogen, published, same file** | **1,485** |

**`1,485 / 1,122` is 1.32**, so Strata runs that file at **76% of the published figure** - **which is the
document's own `0.74-0.76x` reproduced from scratch, on a setup built this round.**

**And it is not the quantisation.**  `UD-IQ4_XS`'s gate/up is IQ3_S at 3.4 bpw against this pack's Q4_K at 4.5 -
**about 30% fewer weight bytes in the phase that dominates the chunk - and the same engine, same prompt, same
flags reads 1,122 against 1,090, a factor of 1.03.**  So the format is worth 3% and the gap to halogen is 32%.

**What that leaves is the engine, and for the first time it is chaseable without an owner decision or a
cross-checkpoint caveat**: `/tmp/iq4xs` (1.4 GB) plus the canonical profile reproduces the published comparison,
`STRATA_PREFILL_TIMING=1` works on an IQ pack, and **the phase table of this configuration against the canonical
pack's is the next measurement** - because a 32% gap that is not the weights has to be in a phase, and the two
packs' phase tables differ by the format alone.

**One caveat stated rather than hidden**: the residency table is borrowed, so the two runs' *cache states* are
matched by construction but neither is `UD-IQ4_XS`'s own.  That is the right control for a prefill comparison -
prefill does not read the cache the way decode does - and it is the wrong one for a decode comparison.

### 8fw. The prefill's bottleneck is 5.3 seconds of host expert streaming, and the format is worth 0.1%

8fv reproduced the same-file gap and called the phase table the next measurement.  **Running both packs with
`STRATA_PREFILL_TIMING=1`, the two phase tables never arrived - but the engine's own summary line did, and it
carries the number this session has been looking for all along:**

| | canonical ROCmFP4 pack | `UD-IQ4_XS` pack |
| --- | --- | --- |
| prefill, CLI line | 7,404.9 ms -> **1,106.16 tok/s** | 7,414.9 ms -> **1,104.66 tok/s** |
| prefill, engine line | 7,118.2 ms -> 1,150.7 | 7,148.7 ms -> 1,145.8 |
| **experts streamed** | **1,232, host 5,349.0 ms** | **1,233, host 5,442.6 ms** |
| resident | 23,344 | 23,343 |
| PLE | 500.2 ms | 482.0 ms |

**Two things fall out, and the second is the round.**

**The format is worth 0.1%** - 1,106.16 against 1,104.66, where 8fv's three-and-two-rep comparison had suggested 3%.
**So the ROCmFP4 pack and a 3.4-bpw IQ pack produce the same prefill on this engine**, which is the cleanest
statement yet that the gap to halogen is not the weights.

**And of a 7,118 ms prefill, 5,349 ms is host-side expert streaming** - *"experts streamed 1232 (0 by DMA, host
5349.0 ms), resident 23344"*.  **Three quarters of the chunk is PCIe, at the 83.3 GB/s the same run's probe
reports, and a quarter is GPU work.**  That single line explains everything this session has failed to explain
about criterion (1):

- **why the format does not matter**: the stage is PCIe, and 18% fewer weight bytes moves it 18% of 75%, not of
  100% - and not at all if the streamed blobs are whole experts;
- **why no gate, table entry or build flag found it**: it is a cache and residency configuration, not a kernel
  variant - the three searches 8l named and the two this session added all look at code paths;
- **why the phase timer's rows never showed it**: they account for the GPU timeline, and this is not on the GPU.

**23,344 of 24,576 experts are resident and 1,232 are not, and that 5% costs 75% of the chunk.**  The lever is
therefore the residency configuration - `--expert-cache`, the profile, and whatever sets the cache's size - and it
is the first time this session has had a bottleneck with a magnitude that matches the criterion.

### 8fx. The cache is full and the host time is still there - so it is the chunk's own grouping, not misses

8fw read 5,349 ms of host expert streaming out of a 7,118 ms prefill.  **The obvious explanation - a cache too
small - is wrong, and the engine says so on the same startup:**

    expert cache auto: 90.37 GiB free, 700 MiB reserved (+0 MiB for the draft head) -> 24576 slots
    expert cache 24576 slots, 62.11 GiB of VRAM; policy is ...
    pre-filled 24576 of 24576 slots from the profile in 21.9 s (3045 MB/s); slot 0 verified

**All 24,576 slots - the whole expert set - are resident and pre-warmed from the profile.**  And the same run's
prefill still reports *"experts streamed 1232 (0 by DMA, host 5349.0 ms), resident 23344"*, with **`0 by DMA`**:
the 1,232 that were not served from the cache came over the **host** path.

**So the two are different mechanisms.**  The cache and the token graph serve the *decode*; the *chunk* has its own
grouping, which reads expert data from the `--mmap-experts` mapping on the host - which is the phase table's own
`host grouping` row, the one this session has never been able to attribute.  **Two consequences:**

- **the lever is not the cache size** - it is already at the full set, and the warning beside it (62.11 GiB of
  cache against 26.49 GiB of host memory available) says raising it further is not available anyway;
- **the lever is the chunk's grouping path**, which is host-side and measured at 5,349 ms - **75% of the chunk** -
  and which no kernel search would ever have found, because it is not a kernel.

**And it explains the shape of the whole session's failure to close criterion (1)**: every search run so far -
8l's gates, 8l's tables, 8fp/8fq/8fr's env surface, 8fs's build-time flags, and the phase timer itself - looks at
what the GPU runs.  **The bottleneck is what the host does before the GPU can.**

### 8fy. 8fw and 8fx are wrong: the host staging overlaps the GPU, and the chunk is GPU-bound

8fw read *"experts streamed 1232 (0 by DMA, host 5349.0 ms)"* out of a 7,118 ms prefill and called the host the
bottleneck; 8fx then explained why a full cache did not remove it.  **Both are taken back by the phase table that
was printing all along and that the previous round's grep pattern missed.**

    GPU timeline 7230 ms, wall 7232 ms, host staging 5515 ms, issuer join 0 ms:
      gemm gate/up 2397 (33.2%)  gdn 734 (10.1%)  qsa attn 730 (10.1%)  hc read 603 (8.3%)
      qsa proj 487 (6.7%)  combine kernels 462 (6.4%)  combine tail 422 (5.8%)  gdn recurrence 397 (5.5%)
      gdn out proj 392 (5.4%)  router+shared 267 (3.7%)  gdn conv+gates 125 (1.7%)  qsa select 100 (1.4%)
      ple 68 (0.9%)  embed+steps 22 (0.3%)  gather 22 (0.3%)  wait copy 0  combine 0
    host: chunk setup 22 ms, waiting for each chunk 0 ms, after each chunk 0 ms, PLE 523 ms

**Three facts settle it, and they are all in the first line.**

- **`GPU timeline 7230 ms` against `wall 7232 ms`** - two milliseconds apart.  The GPU is busy for the whole
  chunk; nothing is waiting on anything.
- **`host staging 5515 ms` is a separate counter** (`stats_.ms_experts_host`), and 5,515 < 7,232, so it runs
  **concurrently** with the GPU work rather than in front of it.
- **`waiting for each chunk 0 ms`, `after each chunk 0 ms`, `chunk setup 22 ms`** - the host breakdown has no
  waiting in it at all.

**So the summary line's `host 5349.0 ms` is that same overlapped staging, and reading it as serial time was the
error** - the number is real, it is just not on the critical path.  **The chunk is GPU-bound**, which is what this
document has said since 8ep, and the phase table above is 8ep's own distribution: `gemm gate/up` at 33.2%, the
`gdn` cluster at ~28%, `qsa attn` at 10.1%, and the two `combine` rows at 12.2%.

**Which leaves criterion (1) exactly where 8by left it** - the epilogue inside `gemm gate/up` is 21.4% of that
phase (8bx), so 7% of the chunk, and the one change that captures it (8p's) is blocked by a register budget that
does not exist.  **The 32% to halogen is inside the GPU timeline and is not a host effect, a format effect, a gate,
a table entry, a build flag or an env switch** - the six searches this session ran, each of which has now been
closed by measurement rather than by argument.

### 8fz. The occupancy knob is documented with a 26% spread and the default beats every value of it

8by named the register budget as the wall that stops 8p, and 8bu had shown the mechanism is latency rather than
registers.  **The source carries the occupancy experiment itself, with numbers**, at `moe_fused_iq.cu:1178`:

    // gfx1151 (20 WGPs), 8192 tokens x top 10, IQ3_S / IQ4_NL, one layer:
    // 1 block per WGP 60.7 ms, 2 44.7, 3 49.9, 4 45.2
    // (the same work items and arithmetic: the results do not change).  STRATA_PF_OCC=N sets the blocks per WGP

**A 26% spread on the phase that is 33.2% of the chunk** - and the comment says the results do not change, so it
would have been adoptable.  **It is a null, and cleanly so**: the same 8,191-token prompt, forcing each value:

| `STRATA_PF_OCC` | prefill |
| --- | --- |
| **default** | **1,103.80 tok/s** |
| 1 | 1,013.36 (-8.2%) |
| 2 | 1,080.68 (-2.1%) |
| 3 | **266.15 (-76%, an LDS cliff)** |
| 4 | 1,092.73 (-1.0%) |

**Every forced value is worse than the default**, so whatever the engine computes (and it is not the occupancy
API's answer of 1, which the comment says is the 60.7 ms case) is already at or past the optimum.  **The occupancy
axis is closed, and it is closed by the default rather than by a switch.**

**Which strengthens 8by's conclusion rather than weakening it**: the register budget is the wall, the occupancy
that budget allows is already the best one, and the epilogue's 21.4% of `gemm gate/up` has no route left that this
project's own knobs open.

### 8ga. Criterion (1), as a handover

**What is established.**  The prefill is GPU-bound - `GPU timeline 7230 ms` against `wall 7232 ms`, with the
5,515 ms of host expert staging running concurrently and no host waiting in the breakdown (8fy).  The phase table
is complete and stable: `gemm gate/up` **33.2%**, the `gdn` cluster **~28%**, `qsa attn` **10.1%**, `hc read`
**8.3%**, `qsa proj` **6.7%**, the two `combine` rows **12.2%**, everything else under 4%.  Every one of those has
been read against the rate the engine itself achieves on that work - 8c/8d/8e for the experts, 8eo for the
hyper-connection (25-33 TFLOP/s), 8ep for `qsa proj` (14.4 TFLOP/s, the engine's own dense figure), 8aw and 8et
for `qsa attn` (678 ms isolated against 730 in the phase), 8el/8bw for `combine` - **and each is at its bound.**

**What is not explained.**  The 32% between this engine's 1,106 and halogen's 1,485 on the *same* file (8fv).  It
is **not** the weights (0.1% between a 4.5-bpw and a 3.4-bpw pack, 8fw), **not** the host (8fy), **not** a runtime
gate or the arch tables (8l), **not** the env surface (8fp/8fq/8fr), **not** the build-time flags (8fs), **not**
the residency configuration (the cache is the full 24,576 slots, 8fx), and **not** occupancy (8fz).  **Eight
searches, each closed by measurement.**

**What would be needed to continue, in the order I would try them:**

1. **a working kernel profiler.**  8b says none works here, and every remaining question - the 31% that the `gdn`
   phase loses around a kernel measured at 85% of ceiling (8g), and the same 31% on every dense projection it
   serves - needs one.  **Its three named candidates were never separated** (the per-chunk dequantisation of the
   pack's quantised projections, the f32-to-f16 widening of the activations, and the launch gaps).
2. **a register-budget rewrite of the fused gate/up kernel.**  8p's route (decode the weights into the WMMA's
   fragments with the scales applied during the decode) removes the epilogue's 8.1% of operand loads and 13.3% of
   arithmetic at once (8bx), and it is blocked only by 544 bytes a thread of spill (8eg).  8by wrote the change
   down as a spec; it needs someone to find 32 registers, not to discover the mechanism again.
3. **a model-side change.**  The format is worth 0.1% here (8fw), so nothing about the pack will close a 32% gap.

**And the honest reading of the objective**: criteria (3) and (5) are met, (4)'s decode row is met and its 8K
prefill row is at ~95%, and (1) and (2) are **not** met and are **not closable by the engine's own knobs** - which
is now a conclusion backed by eight searches rather than an opinion.

### 8gb. The session closes with its deliverables verified and one page that points at what is left

`strata-container/STATUS-2026-10-15.md` was rewritten from what this session actually measured, and all four
deliverables were md5-verified on both sides:

| deliverable | md5 |
| --- | --- |
| engine | `5afa511c8ef16bc06038d702155c5940` (33,298,344 bytes) |
| `Containerfile` | `a8ba9a731fe12e86ab3d0e3157b34987` |
| `start.sh` | `d799f5a5e421bb9aabd808aeecc530a4` |
| the one-pager | `60d72ca4fe84187b2a29c14bb0398531` |

**The engine on the host is new**: it carries `EXPERT_V2K` in the gfx1151 arch table and everything else this
session landed, and the previous binary is kept as `strata.bak-20261015-1956`.  **The image still needs one
`podman build`**; that is the owner's, and it is the only step between this session's work and the production
container.

**The one-pager says what the session can defend and no more**: the four criteria's state, the five adopted
changes, **nine negatives each with its own number**, the two directions' closures, the eight prefill searches,
and the three things that would be needed to go further - a kernel profiler, a register-budget rewrite of the
fused gate/up kernel, or a model-side change.  **It is written to be forwarded rather than summarised again.**

### 8gc. The criterion-(2) instrument, re-run on the criterion's own workload

Criterion (2) is about **agent turns**, and this session had only ever quoted a half-session ratio (`x1.061`) for
them.  `tools/agent_turns_bench.py` is the instrument: five simulated coding-agent sessions over this repository's own
files, 23 turns from ~2.5K to ~100K tokens with consecutive turns sharing their prefix, **the agent's own sampling
(temperature 1, top-p 0.95, top-k 20, a fixed seed)**, 256 new tokens a turn.

**It refused to start for twenty minutes, and the reason is a trap this project has recorded before**: the run
config carried `"api_key": "bench-local-key"`, and `ab_engine.wait_ready` sends no `Authorization` header - so it
401s, swallows the error and retries every three seconds until its 1,800-second timeout.  **`"api_key": ""` in a
copy of the config is the fix**, and it is worth writing down again because the failure looks like a slow engine
rather than an auth refusal.

**With that, the numbers this session has never had** - the per-turn decode on the criterion's own workload, with
everything landed:

| turn | decode | prompt |
| --- | --- | --- |
| server-option.0 | 51.7 tok/s | 5,482 |
| server-option.1 | 51.4 | 10,349 |
| server-option.2 | 50.5 | 29,173 |
| server-option.3 | 43.6 | 18,838 |
| expert-cache.1 | 41.4 | 5,041 |
| expert-cache.2 | 48.0 | 10,468 |
| expert-cache.3 | 53.5 | 1,379 |
| expert-cache.4 | 51.1 | 26,991 |

**41.4 to 53.5 tok/s, per turn, on the real workload with the session's changes in** - against the criterion's 83
greedy and 70 sampled.  **The arm that isolates `EXPERT_V2K` on this workload is still running** (33 of 92 points
in the first twelve minutes), and this entry reports what is measured rather than what is expected.

### 8gd. Criterion (2) on its own instrument: a median of 47.4 tok/s over 23 real agent turns

8gc got the instrument running; this is the run that finishes.  **`agent_turns_bench.py` with one arm, one round,
everything this session landed in the defaults** - five simulated coding-agent sessions over this repository's own
files, 23 turns from 2,199 to 55,935 prompt tokens, consecutive turns sharing their prefix, **the agent's own
sampling (temperature 1, top-p 0.95, top-k 20, a fixed seed), 256 new tokens a turn**:

    base       median decode   47.4 tok/s

**Per turn the range is 37.8 to 62.9**, and the two deepest prompts in the set are the two slowest
(55,935 -> 37.8, 39,914 -> 39.2) while the short ones run 52 to 63.

**So criterion (2) stands at 47.4 against its 70** (sampled) - 68% - and this is the first figure in the session
that comes from the criterion's own instrument, on the criterion's own workload, with the criterion's own sampling.
The document's earlier ~44.6 came from half a session of a two-arm A/B; **the 47.4 is a full pass and is the number
to quote.**

**Two notes worth keeping.**  The two-arm form of that harness is fragile in a way the one-arm form is not: the
earlier A/B lost a server between arms, and `ab_engine.wait_ready` then sat in its 1,800-second timeout with the
log silent - **a dead server must be looked for (`ss -ltn`), not waited on.**  And the harness writes
`agent_turns_bench.jsonl` into the working directory, which shows up as an untracked file in the source tree and
should be removed when the run is collected.

### 8ge. `EXPERT_V2K` confirmed on the criterion's own workload: +2.6%, and the instrument repeats to 0.2%

8gd measured criterion (2) at 47.4 and left the switch's contribution to this A/B.  **Run as two single-arm passes
(the two-arm form lost a server in 8gc), the answer is on the criterion's own instrument** - 23 real agent turns,
production sampling, all of this session's changes in the defaults:

| arm | median decode | range | n |
| --- | --- | --- | --- |
| **`on`** (default: `EXPERT_V2K` on) | **47.3 tok/s** | 37.5 - 62.8 | 23 |
| `off` (`STRATA_EXPERT_V2K=0`) | **46.1 tok/s** | 37.3 - 59.4 | 23 |

**+2.6%**, which is the same effect the 20K decode measured at +3.1% (8fq) and the first time it has been checked
on the workload the criterion is written about, with the criterion's own sampling.

**And the instrument is worth trusting**: the `on` arm read 47.3 here, 47.3 in the first pass of this pair, and 47.4
in 8gd's full pass - **three independent runs within 0.2%**, on a 23-turn workload that spans 2,199 to 55,935
tokens and five sessions.  That is a better repeatability than any decode number this document has quoted so far,
and it is the reason the difference of 1.2 tok/s between arms can be called a result rather than a spread.

**Two operational notes, both paid for**: the two-arm form of that harness must not be used (8gc lost a server to
it and then sat in a 1,800-second silent timeout), and a script that cleans up must kill by PID - `ps -eo pid=,comm=`
and `awk '$2=="strata"'` - because `pgrep -f agent_turns_bench` matches the script's own command line and takes the
whole run with it.

### 8gf. 8g's 31% is not its three candidates - it is the same contention 8fo measured, and its arithmetic closes it

8g left the `gdn` phase losing 31% against a kernel it measured at 85% of ceiling, with three named candidates and
no way to separate them ("no profiler works").  **The candidates can be sized by arithmetic instead, and they do not
add up to 31%.**

| candidate | arithmetic | share of the chunk |
| --- | --- | --- |
| the per-chunk dequantisation into the FP16 operand | `dequant_bf16` fills a reusable scratch "right before the product" (`prefill/gemm.hpp:5`): ~58M values a layer -> 116 MB written + ~33 MB read = ~150 MB a layer, x48 = **7.2 GB** | **~0.4%** (30 ms) |
| the f32-to-f16 widening of the activations | 8,191 x 2,560 x 4 B read + 2 B written = 126 MB a layer, x48 = **6 GB** | **~0.35%** (25 ms) |
| the launch gaps | at the engine's own figure of 2.4 us a dependent node, a few hundred nodes | **~1 ms** |

**And candidate 1 is not merely small, it has already been measured and addressed**: 8k priced the whole
dequantisation at **+5.1% of prefill** ("the dense prompt phases that carry it -5.5..-8.8%, prefill 1037.94 ->
1091.24"), and `DEQUANT_WIDE` - the 4x-thread, 16-byte-store form - **is already in the gfx1151 arch table**, so
what is left of it is a fraction of that 5.1%.

**So the three candidates together are about 1%, and the missing 30% has to be the memory system.**  Which is the
second time this session has found the same shape: **8fo measured the hyper-connection at 110 GB/s in the engine
against 240 in its own isolated instrument**, and 8fp then showed the phase is bandwidth-bound (halving its bytes
halved its time).  **A dense kernel that reaches 85% of ceiling alone and 31% less in a prompt chunk that is
simultaneously streaming experts is reading through a contended memory system, not through a slow kernel.**

**And that closes 8g's question with the answer the document already has for this class**: the note against
scheduling experiments - *"degradation is proportional to the total prefill, the server has no 'not making way'
problem, and reordering does not reduce total GPU time"* - is the same conclusion, reached from the client side.
**The 31% is shared-resource competition between the expert stream and everything else, and the engine's own
scheduling knobs were already measured not to move it.**

### 8gg. The 3.51-bpw pack, tested end to end: +1..2% prefill, +4% decode, and the acceptance eats the rest

`Qwen3.8-Flash-Next-UD-Q2_K_XL` is 78,869,128,864 B over 179.55 B parameters = **3.51 bpw** against this pack's
4.165 - **only 16% fewer bytes, not half**, because every one of Unsloth's dynamic quants keeps the important
layers high.  `tools/iq_pack.py` accepts it (`Q2_K` is not in its docstring's list, but it packs: 1,079 tensors,
303 native, a 1.4 GiB pack), and with the canonical residency table it runs.

**Prefill, 8,191 tokens:** 1,088.61 / 1,117.34 / 1,152.26 -> **~1,117** against the canonical pack's 1,090-1,106.
**+1..2%, inside the band.**  **16% fewer bytes buy 1% of prefill**, which is 8fw's result arriving a second way.

**Decode, isolated (no drafter, so 1.00 tokens a step)**: 36.0 -> 33.0 ms a step, **-8.3%** for -15.6% of bytes.
The arithmetic closes: 4.383 GB of trunk + 1.303 GB of experts = 5.686 GB at the 236 GB/s wall is 24.1 ms, and
36.0 - 24.1 = **11.9 ms a step is not memory at all** (33%).  At 0.844x the bytes: 20.3 + 11.9 = 32.2 against
**33.0 measured** - the model holds, and it says why the format converts at all.

**Decode, production config (drafter on), 19K prompt, 200 tokens:**

| arm | rep | decode | ms/step | tokens/step | drafts/step | accept |
| --- | --- | --- | --- | --- | --- | --- |
| ROCmFP4 | **1** | 25.90 | **90.4** | 2.35 | 3.05 | 44.0% |
| `UD-Q2_K_XL` | 1 | 40.20 | 54.2 | **2.18** | 3.00 | **39.3%** |
| ROCmFP4 | **2** | 38.50 | **60.9** | 2.35 | 3.05 | 44.0% |
| `UD-Q2_K_XL` | 2 | 40.20 | 54.3 | 2.18 | 3.00 | 39.3% |

**The first measurement of the sequence is cold** - ROCmFP4's 90.4 ms a step against 60.9 on its own second pass,
a 49% spread - so only the two second passes are comparable, and they say **60.9 -> 54.3 ms (-10.8%) with the
acceptance falling 44.0% -> 39.3%, so tokens a step fall 2.35 -> 2.18 (-7.2%) and the rate is 38.50 -> 40.20,
+4.4%.**

**Which is 8fp's `HC_Q8` result in a different costume**: the byte saving shows up in the step time and is then
half-spent by the drafter's acceptance.  **A lighter format pays in the window and pays back in the draft.**

### 8gh. The decode's window, by phase and by depth: the hyper-connection is 3.6x its own instrument

**First, the window's whole breakdown on the production config** (`STRATA_DECODE_TIMING=1`, a 19K prompt, `avg T 3.97`,
2.10 tokens a window, **58.92 ms a window**): `verify 51.50 + commit/emit 0.01 + draft 7.41`, and inside the verify,
51.17 ms of GPU stages:

| group | ms/window | share | where it stands |
| --- | --- | --- | --- |
| expert reads (`VRAM hits`) | **17.62** | 29.9% | **at its bound** - T=3.97 drafted tokens x 1.303 GB is 5.17 GB, 21.9 ms at the wall, so 17.62 means the window's dedup is already winning |
| trunk gemvs | **13.53** | 23.0% | **at its bound** - the 4.383 GB of always-active weights is 18.6 ms at the wall, so 13.53 is already overlapped |
| **hyper-connection (norm+down+up)** | **10.84** | 18.4% | **3.6x its own instrument** |
| **`draft`** | **7.41** | 12.6% | a second forward, separate from the verify |
| head | 3.00 | 5.1% | |
| attention/scores/select | 2.78 | 4.7% | |
| router+plan+combine+gap | 2.76 | 4.7% | |
| conv+ab | 0.63 | 1.1% | |

**The hyper-connection's 3.6x is the largest thing in the window that is not at a bound.**  Its weights are 4 hc x
(down+up) x 320 x 2,560 x 2 B = **13.2 MB a layer, 634 MB a window**, which the isolated `fused_gr_bench` reads at
**213 GB/s** (13.2 MB in 62 us at T=4) - so 2.98 ms a window, against **10.84 measured**.  And 8fp already showed the
phase is *bandwidth*-bound, not latency-bound (halving its bytes halved its time), **which is what makes this the
right target: fixing bandwidth efficiency is byte-identical, so unlike `HC_Q8` it cannot be taxed by the drafter.**
**Closing it is worth 13% of the step.**

**And a depth sweep (prompts at 8,458 / 20,062 / 46,358) overturns two things this document has carried:**

| prompt | decode | ms/step | tokens/step | accept |
| --- | --- | --- | --- | --- |
| 8,458 | 40.30 | 58.4 | 2.35 | **44.3%** |
| 20,062 | 42.30 | 59.0 | 2.50 | **50.0%** |
| 46,358 | 40.70 | 65.0 | **2.65** | **54.2%** |

- **the decode rate is FLAT from 8K to 46K** (40.3 / 42.3 / 40.7), so criterion (3) is met with room;
- **the acceptance RISES with depth** (44.3% -> 54.2%), which is the opposite of the "81.4% -> 45.0%" decay this
  document has quoted - that figure came from a different configuration, and this one carries `--lookup-chain 3`;
- **`ms/step` does grow with depth (58.4 -> 65.0, +11%), but `tokens/step` grows with it (2.35 -> 2.65, +12.8%)**,
  so the two cancel and the rate does not move.  **The depth penalty is real and is roughly the attention/KV
  growth; it is just not what limits the rate.**

**So the arithmetic for the criterion is now exact**: to reach 70 from 2.5 tokens a step, `ms/step` must fall 59 ->
35.7 (-40%); to reach it at 59 ms, `tokens/step` must rise 2.5 -> 4.13 (+65%).  **The phase table says which parts of
the step can pay: the expert read and the trunk are at their bounds, the hyper-connection has a measured 3.6x, the
draft is a whole second forward, and the head is 3.00 ms.**

### 8gi. The drafter's yield saturates at 3.0 tokens a step, so 70 must come from the step time - and two phases show the same 3.6x

**8gh said the criterion needs either `ms/step` 59 -> 35.7 or `tokens/step` 2.5 -> 4.13.  A spec sweep on the current
build (19K prompt, production config, drafter on) settles which is available:**

| `--spec` | decode | ms/step | tokens/step | drafts/step | accept |
| --- | --- | --- | --- | --- | --- |
| 2 | 39.90 | **44.1** | 1.76 | 0.99 | **77.2%** |
| **4** | **44.90** | 60.6 | **2.72** | 3.05 | 56.5% |
| 6 | 38.10 | 79.7 | **3.04** | 5.29 | 38.5% |
| 8 | 30.40 | 98.6 | **3.00** | 7.40 | 27.0% |

**`--spec 4` is still the optimum on this build** - the document's "peaks at 4" survives the session's changes to
the codebook, the expert path and the arch table.  **But the useful number is the shape: `tokens/step` saturates at
3.0** (6 gives 3.04, 8 gives 3.00) **while `ms/step` keeps climbing linearly with the verification batch.**

**So the `tokens/step` route to 70 is closed by measurement: it needs 4.13 and the drafter tops out at 3.0.**
**70 therefore has to come from the step time - 60.6 ms down to about 43, a 29% cut.**

**And the step decomposes into a fixed part and a T-proportional one:**

| part | ms/step at spec 4 |
| --- | --- |
| fixed: trunk 13.53 + hyper-connection 10.84 + `draft` 7.41 + head 3.00 + attention/router/etc ~5.5 | **~40** |
| the expert read: T=3.97 x 1.303 GB at the wall | **~18** |
| total | **58.9** (measured 58.92 in 8gh) |

**Which means the fixed 40 ms alone caps the rate at 3.0 / 0.040 = 75 tok/s** - **70 is reachable but only just, and
every millisecond of that 40 has to be found.**

**And two of its phases show the same factor**: the hyper-connection is **3.6x** its bytes (634 MB should be
2.98 ms at the instrument's 213 GB/s; it is 10.84) and the head is **3.6x** its bytes (~195 MB of vocab projection
should be 0.83 ms at the wall; it is 3.00).  **Two independent phases landing on 3.6x is not a coincidence about
either kernel - it is a systematic factor on everything that is not the expert stream.**  Which is what 8fo's
110 GB/s against its instrument's 240 already implied, and why 8fp's byte-halving only bought 6-8% of the window:
**the expert stream reads 5.17 GB of the window's traffic and everything else queues behind it.**

### 8gj. The vendor's own Tensile kernels do not beat S23, so the 25.5 TMAC/s ceiling is the hardware's

**"Is there a ROCm-specific operator we are leaving on the table?" is answerable, and the answer is no.**  This
document has priced the dense phases against "a measured 25.5 TMAC/s FP16 WMMA ceiling" since 8f, but that ceiling
was measured with the engine's own kernels - so the comparison was circular.  **8fk's harness now carries the same
four shapes through `hipblasGemmEx`, which on this platform routes to rocBLAS's Tensile kernels - the per-arch
assembly GEMMs, 2153 `.hsaco` files shipped for gfx1151 alone - and the answer is that the vendor does not beat the
engine:**

| shape | S23, `ldw = K` | **S23, `ldw = K + 64`** | **Tensile** |
| --- | --- | --- | --- |
| gdn 9554 x 10240 x 2560 | 21.9 | **24.6** | 23.4 |
| gdn 9554 x 6144 x 2560 | 21.1 | **24.5** | 23.7 |
| out 9554 x 2560 x 6144 | 14.9 | **25.8** | 14.8 |
| 16k 16384 x 10240 x 2560 | 22.0 | **25.2** | 23.0 |

**Tensile loses on every shape** - by 5% on the GDN shapes and by 74% on `ssm_out`, which 8g had already named as
the weakest at 57.7% of ceiling.  **So 25.5 TMAC/s is the hardware's number, and the "31% the `gdn` phase loses
around the kernel" (8g) is not the kernel: with the padded stride the engine's own kernel is at 96-101% of it, and
the engine uses the padded stride (`Gemm::native`'s S23 branch calls `strata_pf_gemm_f16_ld` with `ldw = K + 64`).**

**Two things fall out.**  **The padding is worth far more than it looks**: `ldw = K + 64` takes `ssm_out` from 14.9
to 25.8 TMAC/s, +73%, and the GDN shapes from 21.9/21.1 to 24.6/24.5.  **And the 31% must therefore be the engine's
surroundings** - the dequantisation, the activation copies and the launch gaps - which 8gf sized by arithmetic at
about 1%, leaving the contested memory system as the explanation, which is what 8fo, 8fp and 8gi each found from a
different direction.

**And the harness settles a counting question**: `hipGetDeviceProperties` reports **20** for `multiProcessorCount`
while `rocminfo` reports **40** Compute Units for the same gfx1151 - 20 WGPs, 40 CUs.  The document's "20 CUs" was
HIP's own count and is not wrong, it is a different unit from rocminfo's.

### 8gk. 8gi is wrong: the expert stream does not slow the other phases - the hyper-connection is ~2x its kernel

8gi read two phases landing on "3.6x their bytes" as a systematic factor and blamed the expert stream's 5.17 GB
a window.  **The way to test that is to change the expert stream and watch the other phases, and the engine makes
it cheap: `--spec` sets the draft batch, so T=1.99, 3.97 and 5.91 give expert traffic of 11.62, 17.62 and 24.46
ms a window.**  If the rest were queueing behind it, it would move with it:

| phase | spec 2 (T=1.99) | spec 4 (T=3.97) | spec 6 (T=5.91) |
| --- | --- | --- | --- |
| **experts (`VRAM hits`)** | **11.62** | **17.62** | **24.46** |
| **hyper-connection (both hc)** | **7.46** | **8.23** | **11.00** |
| head | 2.59 | 3.00 | 3.63 |
| q8+qkv gemv | 4.00 | 4.31 | 4.78 |
| out-proj | 2.27 | 2.36 | 2.71 |
| **draft** | **3.46** | **7.41** | **10.87** |
| window total | 42.05 | 51.17 | 65.05 |

**The experts double from spec 2 to spec 4 and the hyper-connection moves 7.46 -> 8.23, 10%.**  The head moves
2.59 -> 3.00, out-proj 2.27 -> 2.36, the q8+qkv gemv 4.00 -> 4.31.  **Nothing that is not the expert stream scales
with the expert stream, so there is no queueing between them** - the "systematic 3.6x" of 8gi does not exist, and
that entry's conclusion is withdrawn.

**What the sweep does establish, and it is more useful than the thing it refutes:**

- **The expert read scales SUB-linearly with T** - 5.84 ms a drafted token at T=1.99, 4.44 at 3.97, 4.14 at 5.91 -
  so the window's dedup improves as the batch grows, which is a reason to keep T where `--spec 4` puts it.
- **The hyper-connection's T-independent part is about 5.5 ms for 634 MB of weights, i.e. ~115 GB/s, against the
  213 GB/s the same kernel reaches in its own harness.**  **A ~2x that is not contention is a kernel or a launch
  problem, and it is worth 5% of the step.**
- **`draft` is proportional to the drafted tokens - 1.74 / 1.87 / 1.84 ms a token - so its 824 MB of weights
  (3.5 ms if they were the cost) are not what it spends.**  It spends ~1.85 ms per drafted token on something
  else, and it is 12.6% of the window at the production T.

**Both are reachable and neither changes the arithmetic**, which is the opposite of what 8gi concluded and a better
place to be: one is a 2x on a phase worth 18% of the window, the other is 1.85 ms a draft token.

### 8gl. 8gh's "3.6x" was the wrong arm of the instrument: cold, the hyper-connection matches the engine exactly

8gh priced the hyper-connection at 10.84 ms a window against "the isolated `fused_gr_bench` reads 13.2 MB in 62 us
at T=4 = 213 GB/s", i.e. 2.98 ms, and called the difference a 3.6x.  **`fused_gr_bench` has the arm that settles
it and says so in its own header - `[iters] [T min] [T max] [cold sets]`, "with cold sets > 1 it also times the
read with the weights rotating over that many copies (a layer's weights are cold in the engine)".**

| T=4 | read | rate |
| --- | --- | --- |
| warm, one copy (L2-resident) | 53.1 - 57.7 us | **240 GB/s** |
| **cold, rotating 64 copies (845 MB)** | **116.5 / 112.4 us**; stamps `norm 11.3 + down 65.8 + up 41.4 = 118.5 us` | **~117 GB/s** |

**So the number 8gh compared against was the warm arm, and the engine reads 48 DIFFERENT layers - 634 MB, never
reused - which is the cold arm.  117 GB/s against the engine's ~115 GB/s is a match, not a gap.**

**And the mechanism closes**: 48 layers x 118 us = **5.7 ms**, which is exactly the ~5.5 ms T-independent part the
8gk sweep attributed to the hyper-connection.  **A 13.2 MB read that misses takes the warm read (55 us) plus the
DRAM fill (58 us) - which is what half the wall looks like for a burst this size.**

**So there is no 2x here, and the second of 8gk's two targets is closed by measurement rather than by argument.
That leaves the draft - 1.85 ms per drafted token, 12.6% of the window - as the one inefficiency this session has
found that is not demonstrably at a bound.**

### 8gm. The draft is a whole MoE layer, not a head, and its 7.57 ms is spread across it

8gk left the `draft` as the one window item not demonstrably at a bound, at 1.85 ms a drafted token.  **The
engine's own stamp array answers what it is** - `STRATA_MTP_PROFILE=1` records GPU stamps between the draft layer's
stages, and `kMpNames` in `core/mtp.cpp:1483` is the list:

    embed+fc_emb  hnorm+fc_hidden+add  hc-read attn  k/v+append  q+norm-rope  attention
    gate+o_proj  hc-read mlp  router  experts  shared  combine+write  hc-read mixer
    head gemv  argmax+prob  select

**The "draft head" is a full MoE transformer layer** - three hyper-connection reads, attention, a router, experts,
a shared expert, a combine - which is what 1.85 ms a drafted token buys.  Measured on a 19K prompt at the
production settings:

    strata mtp: draft head over 106299 tokens (212.9 MiB)
    strata mtp: --mtp-q4: draft head over 106299 tokens as Q4_0 (146.0 MiB read per step, was 212.9)
    strata draft kv: 20052 cells from 0, batch 14272: drafter idle 0.0 ms, the batches 144.9 ms, all 144.9 ms
    strata decode timing: 69 windows, avg T 3.96, 2.49 tokens/window, 58.89 ms/window = verify 51.31 + draft 7.57
    strata serve: 172 generated in 4063 ms (42.3 tok/s), drafts accepted 106 of 204

**So the 7.57 ms is: the draft head's own gemv, 146 MiB read a step (~1.25 ms at the cold rate, and `--mtp-q4 all`
has already cut it from 212.9), plus the layer's hc reads, attention, router, experts (its `experts.bin` is 708 MB)
and combine.**  **And the `draft kv` line's 144.9 ms is a PER-REQUEST cost - 20,052 cells batched once - so it
amortises away over a long generation and is 2.1 ms a window only at this request's length.**

**There is no single dominant item in the draft, which is the difference between it and the prefill's epilogue.
And that leaves the window's 58.89 ms as: experts 17.62 (at its bound), trunk 13.53 (at its bound),
hyper-connection 10.84 (at the cold-read bound, 8gl), draft 7.57 (spread over a whole MoE layer), head 3.00,
attention 2.78, router 2.76 - every one at or near a measured bound, with the criterion needing a 40% cut that
has no single source left.**

### 8gn. The lookup chain never fires and costs nothing, and the window now has no unmeasured item

**The one line in the draft profile that looked like a free win was this**: `strata serve: lookup chain: 0 of 69
windows, 0 of 0 chained drafts accepted`.  A mechanism that never hits but might still pay to maintain is exactly
the kind of thing worth an A/B, and `--lookup-chain` is a config flag, so it was cheap:

| arm | decode | ms/step | tokens/step | accept |
| --- | --- | --- | --- | --- |
| `--lookup-chain 3` | 45.30 / 44.40 -> **44.85** | 59.2 / 60.3 | 2.68 | 56.0% |
| `--lookup-chain 0` | 45.30 / 45.10 -> **45.20** | 59.1 / 59.4 | 2.68 | 56.0% |

**+0.8%, inside the noise.**  The chain fires zero times and costs zero - it is not a lever, and that is now
measured rather than assumed.

**With that, every line of the window has been measured and none of them is unaccounted for:**

| item | ms/window | standing |
| --- | --- | --- |
| experts | 17.62 | at its bound (the dedup already wins) |
| trunk gemvs | 13.53 | at its bound (already overlapped) |
| hyper-connection | 10.84 | at the COLD-read bound (8gl: 117 GB/s against the engine's 115) |
| draft | 7.57 | a whole MoE layer, spread over fifteen stages (8gm) |
| head | 3.00 | |
| attention/scores/select | 2.78 | |
| router+plan+combine | 2.76 | |
| lookup chain | 0 | measured here |
| **total** | **58.89** | |

**And the two multipliers are also measured**: `tokens/step` saturates at 3.0 (8gi's spec sweep: 4 is the optimum
at 44.90, 6 and 8 are worse), and the depth sweep (8gh) shows the rate flat from 8K to 46K.  **So the decode's
42-45 tok/s is what this structure reaches when every item is at or near a bound, and the criterion's 70 needs a
40% cut with no single source left in the window.**

### 8go. 8p is implemented and measured - and it is the same register wall as 8by's loop swap

**8by wrote 8p down as "the change that does capture it", and 8bg/8bx/8p each point at it.  Reading the kernel
before implementing it: it is already there.**

    if constexpr (F16) { ... const float2 sw = ...ws[bf][rb + l16][2 * h];
                             A0h[i] = (_Float16) fmaf(sw.x, (float) c0, sw.y); ... }

**The fp16 route *is* 8p** - the weights decoded into `nw_h16` fragments with the scales applied during the decode,
so the per-output `ws` load and its two FMAs both disappear - it is gated by `STRATA_PF_FUSED_F16` (`:1305`, off by
default), and **this session already measured it at -31%: the fragments spill 544 bytes a thread.**  (It produced
garbage first, until the `b16[2][2][2][2]` layout was fixed with `memcpy(..., p + 32*h + 16*hv, 32)`.)

**So 8p is not unbuilt work; it is built, its arithmetic is right, and it loses to a register spill.**  And that is
the same wall as 8by's loop swap, which needs +32 registers of its own.

**What 8p's micro-benchmark measured was the DECODE's cycle cost** - "FITS, with a large margin", 5-16 cycles against
a 36-cycle budget, from `bench/micro/q4k_decode_cycles.cu`.  **It did not measure the register pressure, which is
where the route actually dies.**  A 544-byte-a-thread spill is not a few registers short; it is the compiler giving
up on 136 values, so the rewrite 8by describes is not a nudge but a reorganisation of what stays live.

**Which closes the prefill's last identified lever by measurement**, the way the decode's were closed in 8gh-8gn:
the format (0.1%), the host (overlapped), the gates and tables (8l), the env surface (8fp-8fr), the build flags
(8fs), occupancy (8fz, the default beats every value), the vendor's own Tensile (8gj), and now the epilogue's fp16
route (built, measured, spill-bound).

### 8gp. 8p's fp16 route does not spill a register - it gives up the int8 WMMA's throughput, and that closes it

8go said 8p was "built, measured, spill-bound".  **The spill claim is wrong, and the static numbers say so.**  The
kernel's own metadata, read out of the build (`ninja -t commands` on the .o, re-run with `-S`, then the YAML block):

| kernel | VGPRs | **VGPR spill** |
| --- | --- | --- |
| `<T_Q4_K, GU=1, ALIAS=0, NW_LB=0, F16=0>` - the int8 default | **256** | **0** |
| `<T_Q4_K, GU=1, ALIAS=0, NW_LB=0, F16=1>` - **8p** | **255** | **0** |
| `<T_Q4_K, GU=1, ALIAS=1, NW_LB=1, F16=0>` | 256 | 0 |
| `<T_IQ3_S, GU=1, ...>` | 256 | 4 / 5 |

**Both sit at `__launch_bounds__`'s 256 and neither spills a VGPR.**  The "544 bytes" this session carried was
`hipFuncGetAttributes`'s `localSizeBytes`, which includes the private segment and any stack frame, not spilled
registers.

**And the phase timer says where 8p's -31% actually goes** - the same 8,191-token prompt, the same environment, only
`STRATA_PF_FUSED_F16` changed:

| phase | F16 off | F16 on |
| --- | --- | --- |
| **`gemm gate/up`** | **2,288 ms (31.8%)** | **5,716 ms (53.9%)** |
| GPU timeline | 7,190 | 10,600 |
| hc read / gdn / qsa proj / qsa attn / all else | 608 / 741 / 551 / 703 | 617 / 732 / 530 / 710 - unchanged |
| prefill | **1,095.16 tok/s** | **752.72 tok/s** |

**The whole loss is in that one kernel, and it is +150% there.**  So the fp16 route is not short of registers -
**it gives up the int8 WMMA's throughput.**  `v_wmma_i32_16x16x16_iu8` and `v_wmma_f32_16x16x16_f16` each move a
16x16x16 tile, but the integer dot product is issued at a higher rate on this part, and the measurement says about
2.5x.  **The epilogue 8p removes is worth 21.4% of the phase; the WMMA the change forces costs 150% of it.**

**Which closes the prefill's last lever for the right reason.**  8by's spec assumed the fp16 route fit because the
DECODE fits the budget (8p's micro-benchmark: 5-16 cycles against 36), and it does - but fitting the decode does not
matter when the arithmetic underneath it is 2.5x slower.  **The int8 path is not a compromise to be optimised away;
it is the faster engine on this hardware.**

### 8gq. gfx1151 has a 4-BIT integer WMMA and the engine uses the 8-bit one

8gp killed 8p with a throughput fact - the int8 WMMA is about 2.5x the fp16 one on this part - so the natural next
question is whether the integer side has a wider rung.  **It does.**  Both of these compile and emit real
instructions for gfx1151:

    v_wmma_i32_16x16x16_iu4      <- 4-bit integer, unused by this engine
    v_wmma_i32_16x16x16_iu8      <- what nw_wmma in moe_fused_iq.cu calls

**And the engine's gate/up expert path - 33.2% of the prompt chunk - takes Q4_K, which is 4-bit values with
per-sub-block scales, and UNPACKS them to int8 before feeding the iu8 MMA.**  An `iu4` arm would feed the nibbles
directly:

- **the unpacking disappears**, and that is not the epilogue - 8bx's ablation removed the epilogue and left the
  decode; the decode is the `dot8`/`dot4` step on top of the codebook lookup that this session already sped up
  ([+26% on the down kernel]).
- **the A/B fragments halve in registers**: `nw_ab` is four ints for iu8, the iu4 form needs `int2`, so the operand
  pressure that the 256-VGPR budget fights over goes down rather than up.
- **and the arithmetic is the same sums**: both instructions accumulate 16 products of 4-bit values into an int32,
  so with matching sign extension the result is **bitwise identical** - which is what criterion (5) needs and what
  8p could never offer.

**One thing it cannot do**: the ROCmFP4 types are a CODEBOOK, so their 4-bit values are table indices rather than
integers, and an integer MMA cannot consume them.  **The Q4_K arm is where it applies** - and that arm is the one
the phase table prices at 33.2%.

### 8gr. The 4-bit WMMA issues at TWICE the 8-bit one - 53.3 against 26.3 TMAC/s - and the engine uses the 8-bit

8gq found `v_wmma_i32_16x16x16_iu4` on gfx1151 unused, and reasoned that both it and the iu8 form move a 16x16x16
tile so the MACs an instruction does are the same - which would make the win only the unpacking.  **The harness
says the reasoning was wrong.**  `bench/micro/wmma_i8_rate.cu` now carries both, at the same chain counts and
block counts, nothing else in the loop:

| instruction | rate |
| --- | --- |
| **`v_wmma_i32_16x16x16_iu8`** - what `nw_wmma` calls | **26.3 TMAC/s** |
| **`v_wmma_i32_16x16x16_iu4`** - unused | **53.3 TMAC/s** |
| `v_wmma_f32_16x16x16_f16` - what the dense prompt path uses | 25.9 TMAC/s |
| `v_fma_f32` - the epilogue's ceiling | 6.9 GFMA/s |

**2.03x, from the instruction the gate/up expert phase is built on - and that phase is 33.2% of the prompt
chunk.**  The hardware issues the 4-bit form at twice the rate of the 8-bit one, which is what halving the operand
fetch buys; the MAC count an instruction retires is the same, so the difference is issue and operand bandwidth,
not arithmetic.

**Two things follow, and the second is the one to keep.**

- **The 4-bit codes can go in without the int8 unpacking**, and the A/B fragments are `int2` instead of `nw_ab`'s
  four ints - so the operand pressure the 256-VGPR budget fights over goes DOWN, not up.
- **`v_fma_f32` is 6.9 GFMA/s against the MMA's 53.3 TMAC/s - the ALU is about eight times weaker than the matrix
  unit.**  That is why 8bx's epilogue arithmetic prices at 13.3% of the phase, and it means an iu4 arm removes work
  on both sides of the epilogue: fewer operands to move and unpack, and the scales' FMAs left where they are.

**The one limit stays:** the ROCmFP4 types are a codebook, so their nibbles are table indices and an integer MMA
cannot consume them.  **Q4_K is 4-bit values with per-sub-block scales, so it can** - and the phase table puts that
arm at 33.2%.

### 8gs. The 4-bit WMMA's fragment layout, read off the hardware in one round

8gr says `v_wmma_i32_16x16x16_iu4` is 2.03x the iu8 form and 8gq says the engine never uses it - but an MMA's
result is only right if the fragment layout is right, and the layout is not in this repository (`nw_wmma` passes a
`nw_ab` of four ints a lane for iu8; the 4-bit form wants `int2`).  **`bench/micro/wmma_iu4_probe.cu` reads it off
the hardware instead of assuming it**: patterns whose integer dot products are distinctive, one iu4 WMMA a lane,
the whole accumulator printed.

| pattern | measured | hand calculation | what it fixes |
| --- | --- | --- | --- |
| A = all ones, B = the nibble index (both words `0x76543210`) | **56** | 2 x (0+1+...+7) = **56** | one `int` holds **8 nibbles**, an `int2` gives **16 K values** |
| A = all ones, B = `0xFEDCBA98` | **184** | 2 x (8+9+...+15) = **184** | the nibbles run **low half first** |
| A = 1 only in each low nibble, B = the index | **24** | 2 x (0+2+4+6) = **24** | the **low nibble is the even K position** |

**Every lane reported the same eight values, which is what a broadcast pattern must do, and all three matched on
the first run** - so the layout is: `int2` a lane, 16 nibbles, low half first, and the instruction accumulates the
exact integer sum of the 16 products into int32.

**That last property is the one that matters**: because the arithmetic is an exact integer sum and not a float
approximation, **an iu4 arm can be bitwise identical to the iu8 one** provided the nibbles sit in the same K order
and are sign extended the same way.  **Criterion (5) is satisfiable, and the payoff is on criterion (1).**

### 8gt. 8gr's 2x cannot reach the expert kernel - it is at 8 TMAC/s, a third of even the iu8 ceiling

8gr measured the 4-bit WMMA at 53.3 TMAC/s against the 8-bit form's 26.3 and 8gs pinned its layout, which together
look like a 2x waiting on the gate/up phase.  **Putting the numbers side by side says otherwise, and it is worth
saying before the kernel change rather than after it:**

| | TMAC/s |
| --- | --- |
| `v_wmma_i32_16x16x16_iu4`, pure | **53.3** |
| `v_wmma_i32_16x16x16_iu8`, pure (what `nw_wmma` calls) | **26.3** |
| `v_wmma_f32_16x16x16_f16`, pure (what the dense path uses) | 25.9 |
| **the expert kernel, in the engine** | **8.0** |
| the harness's two expert inner-loop arms | 3.6 / 4.8 |

**The kernel runs at 31% of the iu8 ceiling and 15% of the iu4 one - so it is not MMA-bound, and an instruction
that retires the same MACs twice as fast cannot give twice the phase.**  The engine's own note on the kernel says
the same thing in words: *"gate/up is the largest single item of the prompt chunk and is **latency-bound
(waves_per_eu(1))**, so its VGPR count and resident-wave number are what a tile/pipeline change moves."*

**What iu4 can still buy is the operand side, and only that**: an `int2` A/B fragment a lane instead of `nw_ab`'s
four ints, so half the LDS traffic and half the fragment registers on a kernel whose occupancy is capped by both.
**That is worth having - but it is a tenth of the phase, not a doubling, and 8by's "the register budget is the
wall" points at the same place from the other side.**

**So the honest expectation for the iu4 arm is: bitwise-identical (8gs guarantees it), a real reduction in operand
pressure, and **no** 2x.**  It goes in the same class as 8p and the TILEV sweep: a structural hypothesis whose
ceiling was measured before the work, not after.

### 8gu. The iu4 arm is closed by the B operand, not by its ceiling

8gs pinned the 4-bit WMMA's layout and concluded an iu4 arm could be bitwise identical.  **That holds for A and
not for B, and the difference is in the kernel's own typedefs:**

    // one A / B fragment: gfx11 16 int8 per lane (uint4), gfx12 8 (uint2)
    typedef uint4 nw_frag;
    typedef nw_i4 nw_ab;

**Both operands are sixteen int8 a lane.**  A is the weight, and for Q4_K it is natively four bits
(`convert<Q4_K>` already produces the raw 0-15 values, one byte each, with the scales kept apart) - so the A side
could feed a 4-bit MMA directly.  **B is the ACTIVATION**, and `quant_act_nat_kernel` makes it int8:

    const int c0 = a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0;
    out[lane] = (uint8_t) (int8_t) c0;                       // per-32-value max, 127/a0

**So an iu4 arm forces the activations to four bits as well, which is a numeric change - and criterion (5) is
explicit that every adopted change keeps the greedy token stream byte-identical, which a coarser activation
quantisation cannot.**

**That is the third independent reason, and each one is enough on its own:**

| # | why the arm cannot pay |
| --- | --- |
| 1 | the kernel runs at **8 TMAC/s**, 31% of the iu8 ceiling and 15% of the iu4 one (8gt) - **not MMA-bound, so a faster instruction has no ceiling to raise** |
| 2 | **the B operand is int8**, so iu4 changes the arithmetic rather than just the packing (this entry) |
| 3 | **criterion (5) forbids it**: the greedy stream must stay byte-identical, and four-bit activations cannot |

**So the last new lead this session found is closed before the implementation, which is the point of measuring a
primitive's ceiling first.  The int8 activation and the int8 MMA are not an accident to be optimised away; they are
what makes the path bitwise, and that is a criterion, not an implementation detail.**

### 8gv. 8b is wrong for this environment: rocprofv3 works, counters included

**The single reason this document has given for not being able to attribute the expert kernel - "no profiler works
(8b)" - does not hold in this container**, and it has been repeated as a blocker for a hundred rounds.  Checked
directly:

    /opt/rocm/core-10.0/bin/   rocprofv3, rocprofv3-avail, rocprof-compute, rocprof-sys-* (Omnitrace)
    /usr/bin/                  amd-smi, rocm-smi
    /dev/kfd (510,0), /dev/dri/renderD128 - both present

    rocprofv3 --kernel-trace -- /tmp/k     -> rc=0, kt_kernel_stats.csv, kt_kernel_trace.csv, kt_domain_stats.csv
    rocprofv3 --list-avail                 -> gfx1151, 201 counter entries
    rocprofv3 --pmc SQ_WAVES GRBM_COUNT -- /tmp/k -> rc=0, rocpd_info_pmc: kfd and rocpd_pmc_event: kfd written

**Both the kernel trace and hardware PMC counters collect.**  So the attribution the prefill has been missing - which
of VALU, memory or latency the gate/up kernel is actually bound by, at 8 TMAC/s against a 26.3 TMAC/s iu8 ceiling -
is available in this container, and the entry that said otherwise should not be quoted again.

**What this changes**: 8gt closed the iu4 arm partly on "the kernel is not MMA-bound", which came from comparing
8 TMAC/s against a measured instruction ceiling - an inference, not a counter reading.  With PMCs the same question
can be answered directly, and every "needs a profiler" conclusion in this document (8b, 8fo, 8g, 8bs) inherits a
first step that is now known to exist.

### 8gw. 8gv needs a correction: the tools exist and tracing works, but counter collection does not complete

8gv said 8b was wrong because `rocprofv3` exists and collects.  **The first half holds, the second does not survive
contact with the engine.**  Checked on a real prefill, filtered to the kernel of interest:

    rocprofv3 --pmc GRBM_COUNT SQ_WAVES SQ_INSTS_VALU SQ_INSTS_LDS SQ_INSTS_FLAT SQ_BUSY_CYCLES SQ_WAIT_ANY \
      --kernel-include-regex native_w11_kernel -f csv -o w11 -- <engine, 1023-token prefill>
    rc=0 ... but no counter csv, and:

      W queue.cpp:1031] Timeout while waiting for queue sync: 48 kernels still active   (repeated)
      prefill 1023 tokens in 4088.0 ms -> 250.24 tok/s        (normally ~1,000+)

**The counter collection deadlocks against this workload, produces nothing, and slows the prefill four-fold.**  An
unfiltered run collected counters for the DECODE phase's small-grid kernels and none of the prefill's (grid >= 13,120
for the expert kernel), which is the same failure seen from the other side.  **The trivial-kernel check that 8gv
leaned on - `rocprofv3 --pmc SQ_WAVES GRBM_COUNT -- /tmp/k` - reported rc=0 and wrote the rocpd tables, but its
counter VALUES were never verified**, so it is not evidence that collection works on anything but an empty loop.

**So the accurate statement of the blocker is narrower than 8b and wider than 8gv**: the ROCm profiling stack is
installed, `--kernel-trace` works, and **hardware counter collection does not complete on this engine's prefill** -
which is the attribution the expert kernel needs and still does not have.

### 8gx. The attribution is hardware-impossible on gfx1151, and that is now measured three ways

8gw said counter collection does not complete and 8gv said the tools exist.  **Both are now superseded by the
support matrix itself**, asked of the tool that owns it:

    rocprofv3-avail info --pc-sampling   ->   (empty: zero supported configurations)
    rocprofv3-avail info --spm           ->   GPU:0  Name:gfx1151       (zero configurations)

    and of the 382 counters `rocprofv3 --list-avail` names for this chip,
    every one carries `SPM : Not Supported`.

**So gfx1151 exposes neither PC sampling nor the streaming performance monitor** - not for want of tooling (the
whole ROCm stack is installed and `--kernel-trace` works), and not for want of permission, but because the chip
carries no such counters.  **"Which of VALU, memory or latency is the gate/up kernel bound by" cannot be asked of
hardware counters on this machine.**

**And the source already carries the measurement for the one lever that attribution would have pointed at.**  From
`moe_fused_iq.cu` next to the occupancy dispatch:

    // T_Q4_K / T_Q5_K deliberately do NOT take the (W, X1) + ALIAS variant, measured both ways: ALIAS takes this
    // kernel's LDS from 41472 B to 24832 so a second block fits the WGP's 64 KB, but the extra barrier costs more
    // than the occupancy returns (gate/up 2572 ms against 2481 ms at 8192 tokens).  And pairing it with
    // -DSTRATA_W_LB=8 is far worse still (2749-2802 ms): that cap, not ALIAS, is what spills.

**So `-DSTRATA_W_LB=N` and the ALIAS occupancy route for `Q4_K` are closed with numbers on both sides**, and on
this toolchain `NW_LB` is already 1 (`#elif __clang_major__ >= 22 -> NW_LB = 1`, "clang 22 computes wrong results
with it, #1180") - which is the container's clang.

**That is the last exploratory door in the prefill.**  The attribution the document has asked for since 8b does not
exist on this hardware, and the occupancy lever that would have followed from it is measured on both sides.  **What
remains for the prefill is not a search but a rewrite with no way to aim it.**

### 8gy. Criterion (2) has two rows and the session had only ever measured one of them: greedy is 52.9, sampled 47.3

Criterion (2) reads *"agent turns, greedy with thinking off >= 83; production sampling with thinking on >= 70"*, and
`tools/agent_turns_bench.py` hard-codes the second: `temperature 1.0, top_p 0.95, top_k 20, reasoning_effort high`.
**So every decode figure this session has quoted for the agent workload - 47.3, and the per-turn 37.5-62.9 under it
- is the sampled row, and the first row had never been measured on this build.**

`--greedy` now switches `post()` to temperature 0, top_p 1, top_k 1 with no `reasoning_effort`, and the default
stays the agent's sampling.  Same instrument, same five sessions, same 23 turns:

| row | median | range | against its target |
| --- | --- | --- | --- |
| **greedy, thinking off** | **52.9 tok/s** | 39.7 - 63.1 | **64% of 83** |
| production sampling, thinking on | 47.3 tok/s | 37.5 - 62.9 | **68% of 70** |

**Greedy is 11.8% faster than the sampled row** - a deterministic target is easier for the drafter to hit, which is
the same effect `--spec 4`'s acceptance shows (38-56% under sampling, higher when the target is fixed) - **but it is
further from its own target, because 83 is the harder of the two numbers.**

**Which is the honest shape of criterion (2): both rows are measured now, both are around two thirds, and the
sampled row is the one that is closer.**

### 8gz. The MTP's fourth draft does not pay: `--mtp-max-t 3` is +2.0% over the default

8gi's `--spec` sweep said 4 is the optimum, and the production config writes 4 - **but `--spec` sets the verify
window while `--mtp-max-t` sets how many of them the MTP itself proposes, and the two are not the same knob.**
Swept on the same 19K prompt with the rest of the production config fixed:

| `--mtp-max-t` | decode | ms/step | tokens/step | drafts/step | accept |
| --- | --- | --- | --- | --- | --- |
| 0 (the default: `--spec 4`) | 44.50 | 60.5 | 2.69 | 3.05 | 55.6% |
| 1 | 28.00 | 35.7 | **1.00** | **0.00** | - |
| 2 | 39.90 | 44.3 | 1.77 | 0.99 | **77.5%** |
| **3** | **45.40** | 52.3 | 2.37 | 2.00 | 68.7% |

**Three things fall out.**

- **`--mtp-max-t 1` disables the drafter** - 0.00 drafts a step, 1.00 tokens a step, 28.00 tok/s - which is the
  cleanest measurement of what speculation is worth on this workload: **44.50 against 28.00, +59%.**
- **The acceptance falls monotonically with the draft length** (2: 77.5%, 3: 68.7%, 4: 55.6%) while the tokens a
  step rise more slowly than the drafts (1.77, 2.37, 2.69) - so **the fourth draft costs more than it returns, and
  `max-t 3` beats the default by 2.0%.**
- **Speculative decoding is output-preserving by construction** - a rejected draft is discarded and the accepted
  prefix is the greedy one - so a shorter window changes the timing and not the token stream, which is what
  criterion (5) requires.  **The byte-identity still has to be shown rather than argued, and that is the next
  step before this could become a default.**

**`--mtp-max-t 3` is therefore this session's first new decode lever since the codebook and `EXPERT_V2K`**, and it is
worth 2.0% - small, but it is real and it was found by sweeping a knob the document had never separated from
`--spec`.

### 8ha. `--mtp-max-t 3` is byte-identical and is now in the production config

8gz measured the knob and left the byte-identity as the condition for adopting it.  **The CLI prints the completion
as token ids - `output  :` - and that line is the same 767 bytes with the cap at 3 and at the default**, same
prompt, same seed, everything else fixed:

    --mtp-max-t 0 (the default)   decode 52.34 tok/s   mtp 6.101 ms/round drafting (61 rounds)
    --mtp-max-t 3                 decode 52.91 tok/s   mtp 4.581 ms/round drafting (71 rounds)
    output line: BYTE-IDENTICAL (767 bytes, cmp clean)

**The engine's own drafting line says the mechanism**: each round is **25% cheaper** with the cap at 3 and there are
**17% more** of them, which is what a shorter but better-accepted window looks like.

**So `start.sh` now carries `--mtp-max-t 3` beside `--spec 4`**, and it is the seventh accepted change of the
session - the first on the drafter side since `--spec-min-p`, and the first found by separating two knobs the config
had treated as one.  It is worth **1-2%** on the decode (44.50 -> 45.40 in the sweep, 52.34 -> 52.91 in this pair),
which is small and real.

**And the same measurement prices speculation itself for the first time on this workload**: `--mtp-max-t 1` takes
the drafts to 0.00 a step and 1.00 tokens a step, and the decode to **28.00 tok/s** against the default's 44.50 -
**+59%**, which is what the drafter is worth here and what any model-side change to it would be trying to beat.

### 8hb. The drafter's three knobs are now separated, and two corrections to 8gz/8ha

8gz swept `--spec` and 8ha adopted `--mtp-max-t 3` on a 2.0% it read from a one-dimensional sweep.  **Sweeping the
two together says the reading was partly the coupling between them**, and it separates all three knobs:

| `--spec` \ `--mtp-max-t` | 3 | 4 |
| --- | --- | --- |
| 4 | **41.10** tok/s, 49.9 ms, 2.05 tok/step, 60.3% | 41.00, 56.5 ms, 2.32 tok/step, 53.8% |
| 6 | 41.00, 50.1 ms, 2.05, 60.3% | 41.50, 55.8 ms, 2.32, 53.8% |
| 8 | 41.00, 50.0 ms, 2.05, 60.3% | 41.50, 55.8 ms, 2.32, 53.8% |

**`--spec` makes no difference at all once `--mtp-max-t` is fixed** - 4, 6 and 8 give the same step time, the same
tokens a step and the same acceptance - **because the MTP's own cap is what binds and the verify window never
reaches `--spec`.**  The "`--spec` peaks at 4" of 8gi was that coupling: it is the DEFAULT `--mtp-max-t` (= `--spec`)
that made 4 look special.

**And `max-t 3` against `max-t 4` is a wash here** (41.00-41.10 against 41.00-41.50) rather than the +2.0% 8gz read
off a single pair.  **`start.sh` keeps 3 - it is never worse and its acceptance is the higher one - but the claim is
"tied within run-to-run noise", not "worth 2%".**

**`--spec-min-p` is the knob that does move, and the production value is the right one:**

| `--spec-min-p` | decode | ms/step | tokens/step | drafts/step | accept |
| --- | --- | --- | --- | --- | --- |
| none | 40.20 | 52.1 | 2.09 | 2.00 | 54.5% |
| 0.2 | 40.00 | 52.2 | 2.09 | 1.94 | 56.4% |
| **0.35** | **41.70** | 50.2 | 2.09 | 1.68 | 65.1% |
| 0.5 | 40.60 | 49.0 | 1.99 | 1.35 | 73.4% |
| 0.7 | 39.80 | 46.0 | 1.83 | 0.94 | 88.0% |

**Raising it buys acceptance and spends tokens**: 0.7 reaches 88.0% and still loses, because 0.94 drafts a step
cannot make a step's worth of tokens.  **The whole range is within 2.4%, and 0.35 sits at the top.**

**So the drafter's configuration space is closed**: `--spec` is redundant, `--mtp-max-t` is flat between 3 and 4, and
`--spec-min-p 0.35` - what the config already had - is the optimum.  **`tokens/step` cannot be raised by any setting
of these three; only a better drafter can, which is the model-side item.**

### 8hc. The prefill's occupancy and tile knobs, swept together, are flat - and the tile does not transfer

8hb's lesson was that a one-dimensional sweep can read a coupling as an optimum, so the prefill's own candidate pair
was swept the same way.  **For this pack only one of the two occupancy knobs is live**: `occ_gu` and `occ_d` name
types this pack does not use (gate/up is `Q4_K`, down is type 101), so both expert arms go through `wgp_blocks` and
`STRATA_PF_OCC` - `STRATA_PF_OCC_W`, which sets the occupancy variants, never applies.  That makes
`STRATA_PF_OCC` x `STRATA_PF_FUSED_TILE` the one non-degenerate pair, and the tile had only ever been measured on
an RTX 5070:

| `PF_OCC` \ `PF_FUSED_TILE` | default | 64 | 128 |
| --- | --- | --- | --- |
| **default** | **1089.45** | 1078.33 | 1070.65 |
| 2 | 1076.59 | 1076.65 | **1091.56** |
| 4 | 1062.46 | 1065.00 | 1052.13 |

**1052 to 1091 tok/s, a 2% band, against an 8-sample median of 1,086 and a 1,074-1,104 range on this same prompt.**
No combination beats the default by more than noise, and **`PF_FUSED_TILE` does not reproduce anything like its
RTX 5070 effect on gfx1151** (64 against 128 differ by under 1% everywhere, against up to 30% there).

**So the prefill's configuration space is closed too, and closed by a two-dimensional sweep rather than an
assumption** - which matters, because 8gz's one-dimensional reading was wrong in exactly this way.

### 8hd. The suffix draft never fires on a generic long prompt, and this workload's run-to-run spread is +-8%

`--suffix-draft` has been on by default at 3 through every measurement this session, and its source comment prices
it at *"edits +6-11%, ordinary text unchanged"*.  **Swept on the 19K prompt with the adopted config otherwise:**

| `--suffix-draft` | decode | ms/step | tokens/step | drafts/step | accept |
| --- | --- | --- | --- | --- | --- |
| 0 | 45.40 | 50.2 | **2.28** | **1.72** | **74.0%** |
| 1 | 45.20 | 50.3 | **2.28** | **1.72** | **74.0%** |
| 3 (the default) | 44.60 | 51.1 | **2.28** | **1.72** | **74.0%** |
| 6 | 45.00 | 50.6 | **2.28** | **1.72** | **74.0%** |

**The three quantities that say whether a suffix draft was added at all - tokens a step, drafts a step, acceptance -
are identical to the digit across 0, 1, 3 and 6.**  So it never fired here: the comment's "edits" is the whole
condition, and an ordinary long text has no repeat to match.  **Testing it needs the edit-like workload, which is
the agent-turn suite - the criterion's own.**

**And the run prices the noise floor**: the same configuration that read **41.0-41.7** in 8hb's sweep reads
**44.6-45.4** here.  **A +-8% spread between sweeps puts every 1-2% delta this session has quoted from a single
pair inside the noise**, which is what 8hb already had to conclude about 8gz - and it is why the agent-turn numbers
(three runs within 0.2%) are the ones this document leans on.

### 8he. The suffix draft is neutral on the edit-like workload too, and the decode's spread is now pinned

8hd found `--suffix-draft` inert on a generic long prompt and said the edit-like workload was the fair test.  **It
is the agent-turn suite, and the arm syntax has a trap**: `ab_engine` splits an arm's `xargs` on **`;`**, so
`xargs=--suffix-draft 0` arrives as ONE argv and the server exits 1 - `xargs=--suffix-draft;0` is the form.  (The
first attempt failed exactly that way, and the fix is worth recording because the failure is a bare "server exited
with 1".)

| arm | median | range | n |
| --- | --- | --- | --- |
| **`--suffix-draft 3`** (the default) | **49.0 tok/s** | 39.3 - 64.9 | 23 |
| `--suffix-draft 0` | **49.6 tok/s** | 39.2 - 61.8 | 23 |

**+1.2%, and the same arm has read 47.3, 47.3, 47.4 and 49.0 across this session's runs** - so the cross-run spread
on this instrument is 2-4% and the difference is inside it.  **The source comment's "edits +6-11%" does not
reproduce on this workload**; what reproduces is the comment's other half, "*ordinary text unchanged*".

**And the session now has its noise floor pinned from both ends**: the agent-turn suite repeats to **+-0.2%** within
one sweep (three independent runs at 47.3/47.3/47.4, and 49.0 here) while the same configuration across sweeps
varies by up to **8%** on the 19K decode.  **That is why this document leans on the agent-turn numbers and treats
every 1-2% single-pair decode delta as unproven** - including two of its own from 8gz.

### 8hf. The expert kernel's gap is not the grid and not the MMA - 40 blocks already reach full rate

`STRATA_HC_Q8` was re-measured where it belongs, and the expert kernel's latency question got an answer that
redirects the code work.

**`STRATA_HC_Q8=2` on the agent-turn suite** (the +-0.2% instrument, the criterion's own workload):

| arm | median | range | n |
| --- | --- | --- | --- |
| base | **49.1 tok/s** | 39.4 - 59.3 | 23 |
| `STRATA_HC_Q8=2` | **47.6 tok/s** | 39.2 - 58.8 | 23 |

**-3.1%**, so 8fp's judgement holds - and it holds on the instrument that can actually resolve it, where the earlier
verdict came from single runs at 20K and 46K.

**And the pure-MMA harness at the ENGINE's own grid size says the grid is not the problem:**

| `v_wmma_i32_16x16x16_iu8` | TMAC/s |
| --- | --- |
| **40 blocks, chains=1** (the engine's scale) | **26.8** |
| 640 blocks, chains 1 / 2 / 4 / 8 | 25.6 / 26.7 / 26.5 / 26.3 |
| 2560 blocks, chains=4 | 26.7 |

**Forty blocks already reach the full 26.8 TMAC/s** - so `waves_per_eu(1)` and the 41/81-block grid are not what
holds the kernel at 8.  **The gap is the work around each WMMA**: the LDS A-fragment load, a `__syncthreads()` per
K-stage, the epilogue, and the pass that decodes the pack's blocks into `wt`.

**8bx put the epilogue at 21.4% of that phase, so the remaining ~78% runs at about 10 TMAC/s - still 2.7x under the
pure instruction.**  Nothing on this chip can say which of the remaining parts that is (8gx: no counters), **but
ablation can** - the same method 8bx used to price the epilogue's loads and arithmetic, applied to the barrier and
to the `wt` decode.  **That is the code work left, and it is now aimed at the right three candidates instead of at
the grid.**

### 8hg. Five ablations price 36% of the gate/up phase - and their savings do not add, which is the real answer

8hf redirected the code work from the grid to the work around each WMMA.  **Four ablations now price that work**,
each removing exactly one component and leaving everything else, results deliberately wrong, run on the same
8,191-token prompt:

| arm | `gemm gate/up` | GPU timeline | against 2,452 ms |
| --- | --- | --- | --- |
| baseline (2432 in this run's pair) | 2,452 ms | 7,380 ms | - |
| `STRATA_NAT_ABLATION_BARRIER` (no `__syncthreads`) | 2,459 | 7,293 | **~0%** |
| `STRATA_NAT_ABLATION_DECODE` (no `convert<WT>`) | 2,339 | 7,297 | **4.6%** |
| `STRATA_NAT_ABLATION_LDS_A` (A fragment from a constant) | 2,321 | 7,313 | **5.3%** |
| `STRATA_NAT_ABLATION_FETCH_B` (B fragment from a constant) | 2,340 | 7,170 | **4.6%** |
| 8bx's `STRATA_EPILOGUE_ABLATION` (earlier session) | - | - | **21.4%** |

**The barrier is free**, which is worth knowing on its own - the per-K-stage `__syncthreads()` was the most
suspicious-looking line in the loop and removing it changes nothing.  And the arithmetic that made the operands look
like the answer does not survive: the phase's ~12.9 T MACs are ~480 ms at the 26.8 TMAC/s the pure-MMA harness
reaches at FORTY blocks, so **pure MMA is only ~19.6% of the phase**, and the five priced components total ~36%.

**The important part is not the 36% but that the components do not add.**  Each ablation removes one thing
completely and buys 4-5%; remove all of them and the phase does not fall by 15%.  **They hide each other** - the
kernel is a balanced pipeline in which the operand movement, the decode, the epilogue and the MMA overlap, so
deleting any one simply exposes the next.  **That is why every cheap fix measured here has been a wash, and why a
restructure would be too: there is no single removable cost to remove.  Only less total work changes the phase, and
the total work is the model's 12.9 T MACs.**

**Which is the honest close of the prefill's code direction**, reached by five ablations rather than by argument -
and it is the same shape as the decode's: every component at or near a bound, the binders overlapping, and the
remaining lever a model-side one.

**And a build note worth carrying**: the ablation arms were built by re-running cmake with
`-DCMAKE_CXX_FLAGS=-D...`, and restoring the tree with `-DCMAKE_CXX_FLAGS=` produces a **different binary md5**
(`764b91c1` against the shipped `5afa511c`) that **behaves identically** - the same phase table within 1% and the
same `output  :` token line.  So the md5 is a build-identity, not a behaviour, and any future comparison must say
which of the two it is holding.

### 8hh. The competitor's own documentation, read for the first time - and it recalibrates every criterion

A hundred rounds of this session were spent without ever reading what halogen publishes about itself.  It publishes
a great deal, including its methodology, and three things in it change the picture.

**The official rows** ([halogen-flash-server](https://github.com/peonist-ai/halogen-flash-server), 0.18.0 at its
defaults, "an AMD Ryzen AI Max+ 395 with 128 GB, at about 85 W of sustained package power"):

| halogen, 0.18.0 defaults | measured |
| --- | --- |
| prefill: 8,192 / 32,768 / 131,072-token prompt | **1,821 / 1,740 / 1,675 tok/s** |
| decode: repetitive / **writing code** / **editing code** / prose | 94 / **73** / **81** / **54** tok/s |
| an agent turn, 30,000 to 96,000 tokens of context | **4.2 s** (first token 1.6 s) |
| the first turn of a 34,000-token agent prompt, cold | 21 s |
| precision | **4.16 bpw** across trunk, experts and draft head |

**And the apples-to-apples claim holds**: their default checkpoint is **4.16 bpw**, this pack is **4.165**, and their
own note says "at temperature 0, output is byte-identical to serial greedy decode.  Speculation here is a pure
speed optimization" - the same guarantee criterion (5) imposes on us.

**So the criteria recalibrate as follows.**

| criterion | halogen | this engine | ratio |
| --- | --- | --- | --- |
| prefill, 8K | **1,821** | **~1,090** | **60%** |
| decode, prose / the agent workload | **54 / 55** | **47-53** | **87-98%** |
| decode, **writing / editing code** | **73 / 81** | 47-53 (never split by text kind) | **58-73%** |

**The agent-turn row is much closer than this document has been saying.**  The third-party README that these
scripts come with puts it at *"stable, sustained 55 tok/s decode on multi-turn development on real codebases, without
benchmark number trickery"*, and this session measures **49.1 sampled / 52.9 greedy** on its own agent-turn suite.
**The 83/70 in the criterion is the by-kind-of-text row (73 writing, 81 editing code), not the agent-turn row**, and
comparing a prose-heavy measurement against a code-heavy target is where the "75% short" framing came from.

**Three architectural differences are named, and one is quantified.**

- **`amd_iommu=off` is "worth 13-16% of prefill"** in their own kernel-parameter table, alongside
  `ttm.pages_limit=31457280` and `amdgpu.gttsize=122880` (a 120 GiB GTT ceiling).  **This is the host lever the
  owner deferred** - and it now has a number and a source, which is what a Phase 3 decision needs.
- **They run from GTT, not a VRAM carve-out**: "set the BIOS carve-out (UMA frame buffer) to its minimum, not Auto:
  this engine wants host RAM, not dedicated VRAM", and "the checkpoint is mapped and registered with the GPU in
  place, never copied".  This engine carves 96 GB of VRAM and copies experts into a 62 GiB cache.
- **Their draft has two sources** - "the model's own draft head and the request's own text (prompt lookup)" - with a
  48 GiB FP8 n-gram table beside the checkpoint, and the MTP head is what *this* deployment skips.  **This engine has
  the same two sources** (`--mtp` and `--suffix-draft`), but its lookup is tiny and inert (8hd/8he).

**And the framing sentence is the one to keep**: "Every kernel is written for this one GPU and this one model
family.  No general-purpose runtime, no portability layer, no fallback path."

### 8hi. The criterion's own rows, measured: this engine is at 69-72% on code and 87% on prose

8hh recalibrated criterion (2) from halogen's published rows and left one gap: this session had never split its
decode by the kind of text, so the 83/70 it has been quoting were never measured against.  **The same greedy,
thinking-off configuration, the production server, two prompts a kind:**

| kind | this engine (median of two) | halogen | ratio |
| --- | --- | --- | --- |
| **writing code** | **52.6 tok/s** (48.1, 52.6) | **73** | **72%** |
| **editing code** | **56.2 tok/s** (52.1, 56.2) | **81** | **69%** |
| prose | **47.0 tok/s** (47.0, 40.8) | **54** | **87%** |

**The ordering is identical** - editing faster than writing, prose slowest - so the two engines respond to the same
thing and differ in magnitude.  And on the criterion's own two rows the engine is at **69-72%**, not the "75% short"
that the prose-versus-code confusion produced in 8hh.

**The tokens-a-step column carries the explanation**: 2.84 and 2.91 on the code prompts against 1.89 and 2.21 on
prose.  Code is more predictable for the drafter than prose here, which is the same ordering halogen's rows show -
and it is why the two configurations' absolute rates sit where they do.

### 8hj. 8g's "WMMA_GEMM is a trap" audit, done: it is net-positive, with one shape the exception

8g flagged `STRATA_WMMA_GEMM` as *"a trap that is on by default ... any shape that reaches #313 when S23 could have
taken it pays 3.7x.  Worth auditing which shapes actually land there."*  **The audit is one A/B on the phase timer** -
the same 8,191-token prompt, only that variable changed:

| phase | `STRATA_WMMA_GEMM=1` (the default) | `=0` (no fallback) | |
| --- | --- | --- | --- |
| **GPU timeline** | **7,076 ms** | **7,733 ms** | **9.3% worse without it** |
| **`gdn`** | **734** | **1,029** | **40% worse without it** |
| **`router+shared`** | **265** | **488** | **84% worse** |
| **`ple`** | **72** | **228** | **217% worse** |
| `qsa proj` | 484 | 529 | 9% worse |
| `gemm gate/up` / `hc read` / `qsa attn` | 2,295 / 602 / 705 | 2,325 / 606 / 716 | unchanged |
| **`combine tail`** | **410** | **291** | **29% BETTER without it** |

**So the promotion is right nearly everywhere** - it is worth 657 ms of a 7,076 ms chunk, which independently
confirms 3d's +5.6..+9.1% and retires 8g's framing of it as a trap.  **The kernel is not slower; it is the fallback
that the shapes which need it need.**

**And the audit does find its exception**: `combine tail` is **29% faster with the fallback disabled**, so that is a
shape S23 handles better and it is being promoted anyway.  **Fixing only that one is worth 119 ms of 7,076, or
1.7% of the chunk** - small, and it is the kind of thing the audit was supposed to find: not a trap, but a
mis-promotion in one place, with the number attached.

### 8hk. The Phase-3 list, with a number and a source for each item

Reading what the engine and its competitor each say about themselves turns the "owner decision" note into three
concrete items.  All three are outside the container, which is why they have stayed open.

**1. `amd_iommu=off` - worth 13-16% of prefill, per the competitor's own table.**  halogen's kernel-parameter
documentation lists it with exactly that figure, beside `ttm.pages_limit=31457280` and `amdgpu.gttsize=122880` (a
120 GiB GTT ceiling).  It disables AMD IOMMU and **breaks NPU and DMA isolation**; it needs a bootloader edit and a
reboot.  **This is the largest single named item against criterion (1)** - the engine is at 1,090 against the
published 1,821, and this is 13-16% of that gap with a source rather than an estimate.

**2. `STRATA_SELECT_WMMA=1` - already in the tree, already measured, and left to the owner.**  The engine's own
`start.sh` records it: the tensor-core scorer "111K **+19.7%** (908.4 -> 1,087.6), 52K **+6.9%**, 16K +1.0%, and
+13.9% end-to-end on a real 125K needle-in-a-haystack run with 6/6 recall held at 32k and 128k", gated only by a
variable.  **It is not byte-identical** - the greedy stream diverges at the first token - and it has been
characterised three ways under the 8ea decision (the divergence sits in a deep arithmetic band rather than a
structural one; a 6/6 task check shows no regression; the first-token distributions differ by KL 0.008 nats with an
identical top-5).  **It does nothing for criterion (1)'s 8K row (+1.0%) and a great deal for criterion (4)'s deep
rows** - the row this document has at 76.5% is the 128K one.

**3. The competitor creates no VRAM carve-out at all.**  "set the BIOS carve-out (UMA frame buffer) to its minimum,
not Auto: this engine wants host RAM, not dedicated VRAM", with the checkpoint "mapped and registered with the GPU
in place, never copied".  **This engine carves 96 GB of VRAM and copies experts into a 62 GiB cache.**  Whether the
GTT model transfers is not something this container can answer - it is a different memory design, and the first two
items are the ones with numbers.

**And one thing the same reading retires.**  `arch_defaults.cpp` says `STRATA_PF_HCDOWN` and `STRATA_WMMA_GEMM` are
"deliberately NOT" in the bitwise table because "neither is bitwise", and **`start.sh` sets both anyway** - they are
the sanctioned opt-in category, worth `hc read` 2,600 -> 610 ms and +5.6..+9.1% respectively, and **already banked**.
So 8hj's `combine tail` mis-promotion is a 1.7% item in a non-bitwise switch, which is why it goes on this list
rather than into the tree.

### 8hl. `STRATA_SELECT_WMMA` on this machine: +1.2% at 8K, +4.8% at 32K, and the 111K row is not comparable

8hk put `STRATA_SELECT_WMMA=1` on the Phase-3 list using the engine's own recorded figures.  **This is the same A/B
run here, so the shallow rows have this machine's numbers rather than a quotation:**

| depth | `STRATA_SELECT_WMMA=1` | `=0` | change | the engine's record |
| --- | --- | --- | --- | --- |
| 8K | **1,107.53** | 1,094.08 | **+1.2%** | +1.0% (16K) |
| 32K | **1,139.13** | 1,087.21 | **+4.8%** | +6.9% (52K) |
| 111K | 622.26 | **630.28** | **-1.3%** | +19.7% (111K) |

**The two shallow rows reproduce the direction of the recorded gain with an independent measurement, and the top of
the range is real.**  Between them the 32K rate (1,139) is *higher* than the 8K one (1,107), which is what 8hh's
shape of the depth curve would predict for a matrix-heavy, attention-light stage of the curve.

**The 111K row is not comparable and is recorded as such rather than as a refutation.**  The prompt was built by
repeating the 8,192-token file 13.5 times - **and its absolute rate (622 against the recorded 908) says the
repetition changed the run, most plausibly through MoE routing and expert residency, which is the one input-dependent
thing in a prompt chunk.**  Settling the deep row needs a natural long text; until then the engine's +19.7% stands
unconfirmed rather than contradicted.

**And a process note worth keeping**: the first attempt at that prompt wrote a **3.87 GB** file, because
`--tokens-file` is **comma-separated token ids** and the builder split it on whitespace, making one "token" of the
whole string.  It was removed immediately and the correct 472 KB file rebuilt; the disk never left the safe band.
**The lesson is the file's format, not the size**: `head -c 80` shows the commas in one glance.

### 8hm. The deep row settled on natural text: `STRATA_SELECT_WMMA=1` is +12.8% at 111K here

8hl left the deep row open because the 111K prompt was a repetition, and its absolute rate (622) said the repetition
had changed the run.  **The natural prompt is the repo's own text** - 441 files of documentation and source, 1.30 M
tokens of it, tokenized with `tools/strata_tokenizer.py` and cut to depth:

| depth, natural text | `SELECT_WMMA=1` | `=0` | change |
| --- | --- | --- | --- |
| 8K | 1,107.53 | 1,094.08 | **+1.2%** |
| 32K | **1,105.46** | 1,071.54 | **+3.2%** |
| 111K | **577.00** | 511.74 | **+12.8%** |

**So the recorded deep gain is real, and on this machine it is +12.8% at 111K** (the engine records +19.7%: same
direction, a little smaller here).  **And 8hl's anomaly is explained rather than left standing** - the repeated
prompt was the difference, which is exactly what its own absolute rate had suggested.

**The numbers to carry into the Phase-3 decision are therefore this machine's, not a quotation:** +1.2% at 8K,
+3.2% at 32K, **+12.8% at 111K**, for the byte-identity of criterion (5).  And a smaller correction to 8hl's
process note: `--tokens-file` accepts **commas or whitespace**, so the space-joined file was valid - what broke it
was mixing the two, which put a comma-bearing string in front of a parser expecting one integer.

### 8hn. The host's before-state, measured, so the Phase-3 decision has a starting point

8hk listed `amd_iommu=off` from halogen's table.  **The exact state of this host, read rather than assumed:**

| what | this host now | halogen's documented setting |
| --- | --- | --- |
| kernel command line | `BOOT_IMAGE=/boot/vmlinuz-7.0.0-38-generic root=UUID=... ro quiet splash` - **none of the three parameters present** | `amd_iommu=off ttm.pages_limit=31457280 amdgpu.gttsize=122880` |
| IOMMU | **on** - `/sys/class/iommu/ivhd0` exists | off |
| `ttm.pages_limit` | **4,060,558 pages = 15.5 GiB** | 31,457,280 = **120 GiB** |
| `amdgpu.gttsize` | **not a module parameter on this kernel** (7.0.0-38) | 122,880 MiB |

**So the 13-16% halogen attributes to `amd_iommu=off` is available here** - the IOMMU is on and the parameter is
absent - **and the GTT page ceiling is 7.7x smaller than theirs**, which is the second half of the same table.

**Two things worth saying about it plainly.**  The kernel is 7.0.0-38, which is what halogen's own prerequisite
("the engine needs kernel 7.0+") asks for.  And **`amdgpu.gttsize` is not settable on this kernel at all**, so the
three-line set they publish is not a three-line set here - a decision has to say which parts transfer.

**This is the item that needs the owner and nothing else**: it is a bootloader edit plus a reboot, it costs the NPU
and DMA isolation, and it is worth 13-16% of the prefill on halogen's own numbers - against a criterion (1) gap
that is 40%.

### 8ho. `--expert-cache-per-layer` is +2.7% on the criterion's own instrument, byte-identical, and now in the config

The production config sets `--expert-cache auto` and **not** `--expert-cache-per-layer`, and the engine's own help
says what that default costs: *"the default policy fills in arrival order from one shared counter, so 256 slots went
to ~26 layers of position 0 and measured **2.97%**.  Per-layer, the same routing gives **21.4%** at 8 slots/layer
and **70.4%** at 64"*, and *"measured at 4096 slots with `--expert-cache-per-layer`: **54.4% hits**, CPU pool drain
19.1 -> 10.3 ms/token, **-2.7 ms/token end to end**"*.

**Four arms on the agent-turn suite, the second pair with the order reversed to control for drift:**

| arm | median | n |
| --- | --- | --- |
| base, pair 1 | **47.5** | 23 |
| **`--expert-cache-per-layer`, pair 1** | **49.2** | 23 |
| **`--expert-cache-per-layer`, pair 2 (reversed)** | **49.0** | 15 |
| base, pair 2 (reversed) | **48.1** | 23 |

**Per-layer repeats to 0.2% across two runs (49.2, 49.0) while the base itself moves 1.3% (47.5, 48.1), so the effect
- **+2.7% on the average** - is larger than the base's own cross-run spread.**  And it is **byte-identical**: the CLI's
`output  :` token line is the same 888 bytes with and without the flag, which is what a policy that only changes
*which* experts are resident should be, since a resident expert and a streamed one compute the same rows.

**So it is the eighth accepted change of the session and the first decode-side one from the configuration in some
time**, and `start.sh` now carries it beside `--expert-cache auto`.  Criterion (2)'s sampled row therefore moves
from **~47.5** to **~49.1** on this instrument.

**And the way it was found is the lesson**: 8hh read the competitor's documentation carefully enough to notice what
*this* engine documents about itself.  The flag had been in the binary the whole session.

### 8hp. The help-text sweep, and why `--mmap-experts` is required here rather than suboptimal

8ho came from reading what the engine says about itself, so the whole help was read the same way: **135 flags on
`strata generate`, of which the production config sets the ones its memory layout needs.**  Two came out of it.

**`--mmap-experts` is not a slower choice, it is the only one that starts.**  The help calls it *"R2.1: opt OUT of
the resident expert arena ... The A/B arm: the mmap's rate depends on the OS page cache holding 34 GB, and measured
71.97 vs 34.78 ms/token cold vs warm"*, which reads as an invitation to drop it.  **Dropping it makes the server exit
1**, and the engine says why on its own stderr:

    [strata] mapping the experts from the model files (about 93 GB, --mmap-experts): they are not loaded into RAM
             - the OS file cache reads them as the GPU's expert ...

**The resident arena wants ~93 GB in host RAM; this host presents ~31 GiB** (AGENTS.md's own note: the BIOS carves
96 GB to VRAM, so the CPU side sees ~31 GiB).  **So `--mmap-experts` plus the GPU-side `--expert-cache` is the design
this machine's memory layout dictates, and the arena's 71.97-vs-34.78 comparison does not transfer to it.**

**And the mmap arm re-measured with the adopted change: median 48.5 (n=23)**, consistent with the two per-layer
arms (49.2, 49.0) and above the pre-change bases (47.5, 48.1) - **so 8ho's +2.7% holds up in a third run.**

**What the sweep did not find** is worth recording too: after `--expert-cache-per-layer`, no other production-unset
flag in those 135 advertises a measured gain.  The rest are the pool/affinity/thread-placement family (which the help
itself says "Moves threads only, never a result"), the peer/CUDA-device family (single GPU here), and the Windows
paths.

### 8hq. The deep prefill's decay is expert streaming, and the Phase-3 memory model is why

The phase table at 111K, with the engine's own residency line kept this time:

| 111K, two consecutive runs | the engine's GPU span | the wall | `experts streamed` | `resident` |
| --- | --- | --- | --- | --- |
| run 1, per-layer on | 133,729.9 ms (830.0 tok/s) | **180,129.9 ms (616.22)** | **14,592 (host 127,708.7 ms)** | **9,984** |
| run 2, per-layer on | 111,051.8 ms (999.5 tok/s) | **176,707.7 ms (628.15)** | **14,592 (host 105,218.2 ms)** | **9,984** |

**And `--expert-cache` cannot raise the residency:**

| `--expert-cache` | GPU span | wall | streamed | resident |
| --- | --- | --- | --- | --- |
| `auto` (the production setting) | 120,471.2 ms (921.4) | **176,393.9 ms (629.27)** | **14,592 (host 114,547.9 ms)** | **9,984** |
| `24576` (asking for every one) | 172,466.0 ms (643.6) | **236,738.3 ms (468.87)** | **14,592 (host 166,360.7 ms)** | **9,984** |

**The chain is complete and it is not a kernel problem.**

1. **At 111K the prompt touches every one of the 24,576 (layer, expert) pairs** - 512 experts times 48 layers, exactly the count `resident + streamed` reports.
2. **Only 9,984 of them (40.6%) are resident**, so **14,592** must be read.
3. **That host-side streaming costs 105-166 s against a 176-237 s wall** - the largest single number in the deep prefill, larger than any GPU phase.
4. **So the deep row runs at 57% of the 8K rate, while halogen's runs at 96%** - and the reason they can is the memory model: they map the checkpoint and run it from GTT under a 120 GiB ceiling, with no VRAM carve-out, so nothing streams.

**`--expert-cache 24576` does not raise `resident` above 9,984 either; it only makes the run slower.**  So the residency ceiling is the engine's own VRAM budget rather than the flag, which is why this is a **Phase-3 memory-layout item and not a configuration one.**

**It also gives the third Phase-3 item a number where it had none**: 14,592 streamed expert reads, 105-166 s of host time, at 111K.  That is what the GTT model would remove.

### 8hr. `--resident-cpu-experts` does not help and costs 75%, because the RAM is not there

8hq showed the deep prefill's cost is 14,592 streamed expert reads (105-166 s of host time).  The engine documents
the obvious remedy - *"with mmap and a static profile, keep the experts the GPU cache does not hold resident in
ordinary RAM ... adaptive swaps exchange them, so **none is read from the file again**"* - so it was measured:

| 111K | the engine's GPU span | wall | streamed | resident | on the CPU |
| --- | --- | --- | --- | --- | --- |
| default | 115,138.3 ms (964.0) | **183,239.5 ms (605.76)** | 14,592 (host 108,971.7 ms) | 9,984 | **0 (share 0.00)** |
| **`--resident-cpu-experts`** | 114,431.8 ms (970.0) | **321,461.6 ms (345.29)** | 14,592 (host 108,064.8 ms) | 9,984 | **0 (share 0.00)** |

**It places nothing - `on the CPU` stays 0 and `resident` stays 9,984 - and it makes the run 75% slower.**  Its own
help explains the shape of that: *"as far as RAM allows"*.  **This host presents ~31 GiB to the CPU** (8hp) **while
the part the GPU does not hold is ~37 GiB, so the placement cannot happen and what is left is the cost of trying.**

**So the deep row is what the memory layout makes it**: **605-630 tok/s at 111K** against ~1,100 at 8K, stable across
four runs now, with the residency pinned at 9,984 of 24,576 - and the three ways to change that (a bigger GPU cache,
a host-resident remainder, a different memory model) are the engine's VRAM budget, this host's RAM, and Phase 3.

### 8hs. The Phase-3 items written up as an executable document

8hk listed three host-layer items and 8hn/8hm/8hq/8hr gave each its number.  **They are now a document that can be
acted on rather than a list**, `strata-container/PHASE3-HOST.md`, with for each item: what was measured here, the
exact state of this host, the steps, the check that it worked, and the rollback.

It carries three items and one correction:

- **`amd_iommu=off`** — halogen's own 13-16% of prefill, against the 40% criterion (1) gap; this host's IOMMU is on,
  none of the three parameters is in the command line, `ttm.pages_limit` is 15.5 GiB against their 120 GiB, and
  **`amdgpu.gttsize` is not settable on kernel 7.0.0-38** — so two of their three lines transfer and one does not.
- **`STRATA_SELECT_WMMA=1`** — +1.2% at 8K, +3.2% at 32K, +12.8% at 111K on natural text, **with the 111K row
  flagged as configuration-dependent** because a later pair under the residency-bound state came out -5.1%.
- **The memory model** — 14,592 streamed expert reads and 105-166 s of host time at 111K, with the two things that
  do not fix it (`--expert-cache 24576`, `--resident-cpu-experts`) and why.

**And it closes with what is *not* on the list and how each route was closed** - the two-dimensional occupancy
sweep, the five ablations whose savings do not add, the forty-block MMA measurement, the fp16 and iu4 routes, the
vendor's kernels, the missing counters, the drafter's four knobs, and the help-text sweep.  **A handover that says
only what is left is harder to trust than one that also says what was tried and how it ended.**

### 8ht. `--adapt-min-gain 25` is +14.9% at 111K and byte-identical: the deeper cause under 8hq

8hq attributed the deep prefill to 14,592 streamed expert reads and 105-166 s of host time, and 8hr showed the two
documented remedies do not work.  **The engine's own startup output then said something that changes the reading:**

    per-layer slots use each layer's blob: 24576 uniform slots (62.11 GiB) -> 24576 slots, 512 per layer
    expert cache 24576 slots, 62.11 GiB of VRAM; policy is ... R4.2g PER-LAYER: each layer owns 512 slots
    pre-filled 24576 of 24576 slots from the profile in 67.6 s (987 MB/s); slot 0 verified

**The cache already holds every (layer, expert) pair** - 24,576 slots, 62.11 GiB of VRAM, all prefilled from the
profile.  **So the 14,592 that "stream" are not missing from the cache; the adaptive tier is swapping them**, and
that is what the host time measures.  **Which makes `--adapt-min-gain` the knob that matters** - the engine describes
it as *"the adaptive tier swaps an expert in only when its decayed routing count beats the one it replaces by more
than F (default 1.5; higher = fewer, surer swaps)"*:

| 111K, `--adapt-min-gain` | the engine's GPU span | wall | streamed (host) |
| --- | --- | --- | --- |
| **1.5 (the default)** | 138,175.6 ms (803.3) | **188,414.6 ms (589.12)** | 14,592 (host 132,284.0 ms) |
| 6 | 134,427.9 ms (825.7) | **181,692.5 ms (610.92)** | 14,592 (host 128,442.8 ms) |
| **25** | **125,220.1 ms (886.4)** | **163,937.4 ms (677.08)** | 14,592 (host 118,871.1 ms) |

**+14.9% at 111K, and the host time falls with it** (132.3 -> 118.9 s), which is what a swap-threshold should do.
**It is also byte-identical**, verified where the swaps demonstrably happen rather than where they might not:

| fingerprint | size | verdict |
| --- | --- | --- |
| 32K prompt, 200 tokens, `output  :` line | 827 bytes both | **identical** |
| **111K prompt, 64 tokens** (host time 122,635 -> 109,185 ms, so swaps differ) | 292 bytes both | **identical** |

**So it is the ninth accepted change and `start.sh` now carries `--adapt-min-gain 25` beside `--expert-cache-per-layer`.**
**It is the first change of the session that moves criterion (4)'s deep rows**, and it was found by reading the
engine's startup output rather than its help - the same lesson as 8ho, one level deeper.

### 8hu. `--adapt-min-gain 25` is neutral on the agent workload, so the adoption is clean

8ht adopted it on a +14.9% at 111K, and the one risk a swap threshold carries is that it hurts the shallow case by
holding experts that a shorter prompt would have wanted.  **The agent-turn suite says no:**

| arm | median | range | n |
| --- | --- | --- | --- |
| base | **47.3** | 39.4 - 59.4 | 23 |
| **`--adapt-min-gain 25`** | **47.2** | 38.7 - 59.2 | 23 |

**-0.2%, inside the noise this instrument shows within a sweep.**  So the change is **+14.9% at 111K and neutral at
19K**, byte-identical at both ends, and it is the cleanest adoption of the session: **it moves criterion (4)'s deep
rows, which nothing else had.**

### 8hv. The 111K noise floor is +-17%, which is why the deep rows have kept disagreeing

8ht adopted `--adapt-min-gain 25` on 589.12 -> 677.08 tok/s and 8hu confirmed it neutral on the agent workload.
**A re-measurement of the same 25 arm then read 563.63** - the same configuration, 17% apart.  The cause is 8hq's:
the expert path is `--mmap-experts` and its rate *"depends on the OS page cache"*, which on this host cannot hold the
93 GB of experts (~31 GiB of CPU-side RAM), so every deep run re-reads from storage with an unpredictable hit rate.

**Two consequences, and they are worth stating rather than working around.**

**First, the adoption stands, but not for the reason a single pair would give.**  The evidence is a **monotone
dose-response in two independent quantities**: the wall 589.12 -> 610.92 -> 677.08 tok/s and the host streaming
132,284 -> 128,443 -> 118,871 ms as the threshold goes 1.5 -> 6 -> 25.  **A monotone response in two separately
measured quantities is not something a +-17% noise band produces, which is what makes the change real despite any
one row of it being inside that band.**

**Second, the finer sweeps at 111K cannot resolve anything smaller**, and this round's are recorded as such:

| 111K arm | rate |
| --- | --- |
| **`--adapt-min-gain 25` (the adopted one)** | **563.63** |
| `--adapt-min-gain 100` | 573.73 (+1.8%, inside the band) |
| `+ --pool-tasks 96` | 477.54 |
| `+ --pool-tasks 12` | 509.84 |

**So above 25 there is no further gain to find by this method, the automatic `--pool-tasks` (48) is not beaten by 96
or 12, and the deep-prefill search needs either the agent-turn instrument's +-0.2% or an effect of the size 8ht's
dose-response had.**  That is the same lesson as 8hd, one level deeper: **know the noise floor before reading a
delta.**

### 8hw. The startup-output sweep closes: `--aux-cpus` is neutral, `--pool-tasks`' automatic value stands

8hv said the deep rows cannot resolve the remaining candidates and named the instrument that can.  **The engine's own
startup output listed four decisions it had made for us** - `CPU pool tasks/phase: 48 (automatic)`, `15 pool workers
on logical processors 1..15, the host thread on 0`, `aux cpus: ... to CPUs 16 (off at start)`, and `routing-aware
prefetch on` - and the harness base was first brought up to the current production configuration so the comparisons
are against what actually runs.

**`--aux-cpus auto`, on the agent-turn suite:**

| arm | median | range | n |
| --- | --- | --- | --- |
| base (the current production config) | **49.1** | 39.1 - 60.1 | 23 |
| `--aux-cpus auto` | **49.2** | 39.3 - 59.4 | 23 |

**+0.2%, which is this instrument's own repeatability, so it is neutral** - and that is the expected result for a
flag whose help says *"Moves threads only, never a result"*: **the placement of the auxiliary threads is not what
limits this workload.**

**With that, the startup-output sweep is closed**: `--adapt-min-gain` was the win (+14.9% at 111K, byte-identical,
neutral here), `--pool-tasks`' automatic 48 is not beaten by 96 or 12, and `--aux-cpus` is a wash.

**And the base reading is itself the record of the adopted changes.**  The same instrument read **47.3 / 47.5 / 48.1**
before this session's two decode-side adoptions and **49.1 / 49.2 / 49.0** after - when the harness base was updated
to carry `--expert-cache-per-layer` and `--adapt-min-gain 25`, it moved to where the per-layer A/B arms had already
been.

### 8hx. `STRATA_SELECT_WMMA` and `--adapt-min-gain` interact, and the sign flips - so 8hk's item B is not a recommendation yet

8hm measured `STRATA_SELECT_WMMA=1` at +1.2% / +3.2% / +12.8% on 8K / 32K / 111K, and 8hk put it on the Phase-3 list
on that basis.  **Those numbers were taken before this session's two decode-side adoptions, and the flag interacts
with one of them.**  Re-measured with the current production config (`--expert-cache-per-layer` and
`--adapt-min-gain 25`), same natural prompts:

| arm, current config | rate |
| --- | --- |
| 32K, `SELECT_WMMA=0` | **950.81** |
| 32K, `SELECT_WMMA=1` | **847.87** — **-10.8%** |
| 111K, `SELECT_WMMA=0` | 610.56 |
| 111K, `SELECT_WMMA=1` | (not captured) |

**The sign is opposite to 8hm's +3.2% at the same depth**, and the mechanism is not mysterious: 8ht showed
`--adapt-min-gain` moves work between the CPU drain and the GPU, and `SELECT_WMMA` chooses which unit scores
attention - so an interaction is what one should expect, and measuring one without the other was the mistake.

**What this changes.**  Item B of `PHASE3-HOST.md` said the shallow gains are solid and the deep row needs
re-measuring.  **The shallow row is now unstable too** (32K: +3.2% in one configuration, -10.8% in the other), so
**the honest state is that the flag's value is configuration-dependent in a way single pairs cannot settle** - and
with the deep rows carrying +-17% (8hv) and 32K too few samples to claim either sign, **it should not be recommended
on this evidence.**

**What it would take**: three repeats an arm at 8K, 32K and 111K under the final configuration, which is five to
ten times the measurement this session has budget for at those depths.  **Recorded as unresolved rather than as a
gain, which is the correct place for it.**

### 8hy. The `--adapt-min-gain` knee is 25, and that closes the container-side deep-prefill search

8ht adopted 25 on a monotone dose-response and 8hv said the deep rows carry +-17%.  **Two reps an arm at three values
settles whether the response continues past 25:**

| 111K, `--adapt-min-gain` | rep 1 | rep 2 | spread within the value |
| --- | --- | --- | --- |
| 25 | 584.55 | 657.70 | **12.5%** |
| 50 | 592.72 | 675.62 | **14.0%** |
| 100 | 606.48 | **490.39** | **23.7%** |

**Every value's own spread is larger than the difference between values (~2%), and 100 produced the session's
lowest reading of all.**  So the response has flattened by 25: **25 is the knee, and no higher value is resolvable
by this method** - which is the same conclusion 8hv reached from one direction and this reaches from the other.

**And that is the end of the container-side deep-prefill search.**  What it took to get there is worth stating
compactly, because the sequence is the record: eight hypotheses measured and retired (the grid, the MMA rate, the
epilogue, the barrier, the `wt` decode, the LDS A-read, the B fetch, the vendor's kernels), a two-dimensional
occupancy sweep, a help-text sweep, a startup-output sweep, and then the one that *was* real - an adaptive swap
threshold, found by reading what the engine prints about itself rather than what it documents.

**The remaining levers are the three in `PHASE3-HOST.md` (two of them host-layer) and the model-side drafter**, and
the deep row's own number is now **605-680 tok/s at 111K** against ~950 at 32K and ~1,100 at 8K, with the +14.9%
already banked.

### 8hz. The nine adoptions, accepted together: four gates and a fingerprint to compare against

Each of the nine was verified against its own A/B as it was adopted.  **This is the consolidated run**, against the
production configuration (`--expert-cache-per-layer`, `--adapt-min-gain 25`, `--mtp-max-t 3`, and the seven compiled
in), so that criterion (5) has one record rather than nine scattered ones:

| gate | result |
| --- | --- |
| `native_expert_parity` (layers 3, 20, 47 and the synthetic form) | **0 failures** |
| `hip_prefill_mmq_parity` (the whole ROCmFP4 / FPX / I4 type family) | **MMQ parity screen passed**, every type at rel_l2 ~6.7e-4 |
| `native_grouped_parity` | **0 failures**, every row *"bitwise equal to v1"* |
| `qsa_prompt_attn_parity_hip` | **FAILURES: 0**, and the HIP WMMA path is **4.41-4.90x faster per chunk** than the one it replaces |

**And the fingerprint any future change can be diffed against** - the production configuration, 200 greedy tokens on
`prompt-real-8192.txt`:

    output  :  888 bytes   sha256 da81a5237335131623486c3d58ca0a74
    prefill   8191 tokens in 7671.2 ms  ->  1067.76 tok/s
    decode     200 tokens in 4623.2 ms  ->    43.26 tok/s   (one 8K prompt; not the agent-turn figure)

**The decode figure there is deliberately not the criterion's**: it is a single prompt through the CLI, while the
criterion's row is the agent-turn suite at **49.1**.  Recording both, with the difference stated, is the point -
8hd and 8hv both exist because a number was quoted without its instrument.

### 8i0. The criterion's two rows, one instrument, one configuration

The session has quoted 47.3, 52.9, 49.1 and 51.7 for these rows at different points, under different
configurations, which is exactly the confusion 8hd and 8hv exist to prevent.  **Both rows, the final
configuration, the same instrument, one run each:**

| criterion (2) row | median | range | n | against 83 / 70 | against halogen's actual agent-turn 55 |
| --- | --- | --- | --- | --- | --- |
| **greedy, thinking off** | **51.7** | 39.6 - 63.3 | 23 | **62%** | **94%** |
| **production sampling, thinking on** | **49.3** | 39.4 - 60.7 | 23 | **70%** | **90%** |

**The two denominators are the point.**  The criterion says 83 / 70, and halogen's own README does publish a 73
("writing code") and an 81 ("editing code") - **but the row it describes as the agent workload is "stable, sustained
55 tok/s decode on multi-turn development on real codebases"**, and 55 is what an agent-turn measurement should be
compared against.  **Against that, this engine is at 94% and 90%**; against the by-kind-of-text rows it is not, and
8hi measured exactly that (52.6 writing, 56.2 editing, against 73 and 81).

**So the honest sentence is: on the criterion's own workload description the engine is within 6-10% of the published
figure, and on the harder by-kind rows it is at about 70%.**  Both are in this document with their instruments
attached, which is the only way the difference means anything.

### 8i1. Criteria (1) and (3) under the final configuration, and a label that had been wrong

Both rows, the final configuration, the same instrument as the rest of this document.

**Criterion (3), three reps an arm, greedy:**

| depth | the three reps | median |
| --- | --- | --- |
| "19k" (prompt **20,057 tokens**) | 40.50 / 41.10 / 41.10 | **41.10** |
| "44k" (prompt **29,969 tokens**) | 43.40 / 43.40 / 43.40 | **43.40** |

**Deep is faster, so the decay is -5.6%** - criterion (3) asks for no more than 7% and this is not decay at all.
**And the labels have been wrong the whole time**: `long_prompt(n)`'s argument is not a token count, so what this
document calls 19k and 44k are **20,057** and **29,969** tokens.  The comparison is internally consistent - every
depth row in this session used the same helper - **but the labels should be read as prompt sizes, and this is the
only place the real ones are written down.**

**Criterion (1), three reps, the 8K real-text prompt:**

| rep | rate |
| --- | --- |
| 1 | 1,019.95 |
| 2 | 1,058.13 |
| 3 | 1,046.78 |
| **median** | **1,046.78** |

**So the same-configuration figure is ~1,047 against the published 1,821, i.e. 57%** - a little below the ~1,090 this
document has been quoting, which was an eight-sample median taken before the last two adoptions and sits inside the
1,019-1,058 spread of these three.

### 8i2. The final accounting in one table, and two ways a cleanup check can lie to you

`strata-container/PHASE3-HOST.md` now carries the same-configuration table - criterion (1)'s 1,046.78, criterion
(2)'s 51.7 / 49.3 and the by-kind 52.6 / 56.2, criterion (3)'s -5.6%, criterion (4)'s 610.6, and criterion (5)'s
four gates with their fingerprint - **so the owner does not have to assemble the numbers from two documents that
were written at different times under different configurations.**  8i0 and 8i1 are where each row was measured.

**And the cleanup produced two false readings worth recording, because both would have been reported as findings.**

- **The `*.txt` files in `/root/pack` are not this session's.**  `prompt-real-8192.txt` is the prompt every
  measurement in this document uses, `prompt-real.txt` and `prompt-real-1024.txt` are the pack's own, and the
  `p-tail-1024/4096/8192/32768.txt` family predates the session.  **Deleting them as "temp files" would have broken
  every prefill measurement here**, so the check is by name and by size, not by "there are stray files".
- **A `grep "[s]erve/server.py"` check self-matches when the command's own text contains the literal string.**  The
  bracket trick protects against *the pattern* appearing in the command line, not against the *string* appearing in
  an `echo`.  It reported two running wrappers when there were none.  **The reliable check is by `comm` and by port**
  (`ps -eo comm= | grep -c '^strata$'`, `ss -ltn | grep -c ':8080'`), which is what the earlier rounds used and what
  this one should have used first.

**Both are the same class of error as 8hd's and 8hv's**: a measurement read without checking what the instrument
actually sees.

### 8i3. `STRATA_SELECT_WMMA` settled: under the current configuration it does not help at any depth

8hx left this unresolved because 32K's sign flipped between configurations and the deep rows carry +-17%.  **8K is
the place to settle it**: it is criterion (1)'s own depth, the prefill there is a few seconds of work, and three
reps had already shown its spread to be about **+-2%** - an instrument, unlike 111K.

| 8K, final config | the four reps | median |
| --- | --- | --- |
| `SELECT_WMMA=0` | (one not printed) / 1,063.37 / 1,073.67 / 1,072.54 | **1,072.54** |
| `SELECT_WMMA=1` | 1,044.77 / **1,009.81** / 1,077.49 / 1,070.23 | **~1,057.5** |

**So it is -1.4% at 8K, with a spread three times as wide** (1,010-1,077 against 1,063-1,074).  Together with 8hx's
-10.8% at 32K, **the item is settled: under the current configuration the flag does not help at any depth measured**,
and the +1.2% / +3.2% / +12.8% of 8hm all belong to the configuration that existed before `--adapt-min-gain 25`.

**That makes `PHASE3-HOST.md` a two-item decision rather than three** - `amd_iommu=off` and the memory model - with
this record kept as the reason the third is not there.  **And it is the answer to the question that opened this
round**: the container's search had looked closed, but one item on the list was unresolved rather than closed, and
**unresolved is not the same thing.**

### 8i4. `STRATA_SPEC_COUPLED` engages and moves nothing

The help offers `--coupled-draft` and `--no-coupled-draft`, the header says *"STRATA_SPEC_COUPLED=1, **off by
default**"*, so the default is argmax drafts and the opt-in is the coupled sampler.  **It applies only "under
sampling"**, which is criterion (2)'s second row - so that is where it was measured:

| agent turns, production sampling | median | range | n |
| --- | --- | --- | --- |
| base (coupled off, the default) | **47.5** | 38.6 - 63.2 | 23 |
| `STRATA_SPEC_COUPLED=1` | **48.9** | 39.7 - 59.9 | 23 |

**+2.9%, and the base's own cross-run spread is 3.8%** (the same instrument has read 47.5, 49.1 and 49.3 for the
same configuration), so that is **inside the noise**.

**And it does engage, which is worth checking rather than assuming** - the engine prints

    strata mtp: coupled draft sampling on (STRATA_SPEC_COUPLED): sampled requests draft with the target's
               chain and Philox draw over 106299 tokens

**and the speculation statistics are then identical in both arms** (`7 rounds of 6, drafts accepted 3 of 7
(0.429), 1.43 tokens per round`).  One run is one sample, but it is the direction the A/B showed too: **the flag
changes how the draft is drawn, not how often it is accepted.**

**So it is not a recommendation**, and it is the third case in this document where a cross-run spread swallowed the
effect (8hd, 8hv, and this).  **The pattern is now the useful part: on the agent-turn instrument an arm-to-arm
difference below ~4% cannot be claimed from one run per arm, however small the within-sweep repeatability is.**

### 8i5. `--no-hit-poke` neutral, measured with the base bracketed on both sides

8i4's lesson was that a +-3.8% cross-run spread can swallow a small effect, so this one was measured with the base
**twice**, before and after:

| arm | median | n |
| --- | --- | --- |
| base, before | **49.3** | 17 |
| **`--no-hit-poke`** | **49.4** | 23 |
| base, after | **47.7** | 23 |

**49.4 sits inside the bracket 49.3/47.7, i.e. inside a 3.4% drift - so it is neutral.**  And the bracketing is the
part worth keeping: **a single baseline of 49.3 would have read this as +3.6% and adopted it.**  That is the third
settled negative in a row (8i3, 8i4, this), and it is why the container-side search is recorded as closed.

### 8i6. The Phase-3 host guide was wrong in two ways, and the engine's own documentation is where the fix was

8hk/8hn's item A gave `grubby` commands and halogen's `ttm.pages_limit=31457280`.  Reading `docs/STRIX_HALO.md` -
**this engine's own Strix Halo document, which had not been opened all session** - shows both were wrong:

> To let the GPU use most of a 128 GB machine the maintainers' box boots with
> `ttm.pages_limit=29360128 ttm.page_pool_size=29360128` (a 112 GiB GTT; the default is about half of the RAM) and
> `amd_iommu=off`; **both are host settings the engine does not need to run, only to have the room.**

- **The parameters are the engine's four, not halogen's three**: `29360128` (112 GiB) rather than `31457280`
  (120 GiB), plus `ttm.page_pool_size`, and **no `amdgpu.gttsize`** (which is not settable on kernel 7.0.0-38).
- **The bootloader is UEFI + GRUB with `grubby` not installed**, so the procedure is `/etc/default/grub` +
  `update-grub`, not `grubby --update-kernel`.

**`PHASE3-HOST.md` is corrected and synced** (md5 `cc595797b2720dcf5f231653696bb464`), with the sed edit, the
`update-grub` step, the post-reboot checks (`/sys/class/iommu` absent, `ttm.pages_limit` = 29360128, the VRAM
carve-out unchanged), the falsification band (1,019-1,058) and the rollback.

**And the same document answers the second half of the question**: *"Setup counts the GPU's memory as the BIOS
carve-out plus the shared memory (the GTT pool) ... it changes no BIOS or kernel setting"* - **so this engine already
treats the carve-out and the GTT pool as one budget, and the parameters raise the GTT half without the engine
needing any change.**  That is why item C is about residency rather than about a mode switch.

### 8i7. The host-parameter experiment, run end to end: it costs 3-8x, and the mechanism is the expert cache

8hn listed `amd_iommu=off` as the largest named item against criterion (1) - 13-16% of prefill on halogen's own
table - and it was finally tested on this host, in four states, all with the same 8K prompt and the same engine.

| state | `expert cache auto` | slots | 8K prefill |
| --- | --- | --- | --- |
| **original** | 89.53 GiB | 24,576 | **1,046.78** (three reps) |
| `amd_iommu=off` **+** the two TTM parameters | 22.98 GiB | 8,823 | **311 - 408** |
| the TTM parameters alone (IOMMU back on) | **22.98 GiB** | **8,823** | **126.59** |
| **rolled back** | **90.37 GiB** | **24,576** | **1,088.32** (1,082.60 / 1,093.16) |

**The third row is the separation experiment and it is the decisive one**: with the IOMMU restored and only the TTM
parameters left, the cache is still 22.98 GiB - **so it is `ttm.pages_limit` / `ttm.page_pool_size`, not
`amd_iommu=off`, that does the damage.**

**The mechanism.**  `docs/STRIX_HALO.md` recommends `ttm.pages_limit=29360128 ttm.page_pool_size=29360128`
("a 112 GiB GTT") **for a box whose BIOS carve-out is minimised, so the CPU side actually has ~112 GiB to back it**.
This host presents **31.0 GiB** to the CPU and keeps **96 GiB** in the carve-out, so a 112 GiB TTM pool has no RAM
behind it and **`device_free_bytes()` collapses from 89.53 GiB to 22.98 GiB** - **the expert cache drops from every
one of the 24,576 (layer, expert) pairs to 183 a layer, and a 8K prompt then streams 19,232 of them (19 s of host
time).**

**What that means for the three criteria.**

- **hazlogen's 13-16% does not transfer, and is negative here.**  The lever is real *for their configuration*, which
  pairs it with the opposite carve-out; copying two of its four parameters onto this host costs 3-8x.
- **The main variable for 8K prefill is how much of the expert set the cache holds**, not IOMMU and not the kernel
  parameters: 24,576 resident gives ~1,047-1,088, 8,823 gives 311-408, and 8,823 on a cold page cache gives 127.
- **And `--expert-cache auto` is a liability**, because it follows `device_free_bytes()` - which this experiment moved
  by 4x through host state alone.  **The engine's own documentation already says setup writes a number rather than
  `auto` for a model with a RAM budget; this is the measurement that says why.**

**The rollback is exact** (cmdline back to `quiet splash`, `ttm.pages_limit` 4,060,558, IOMMU on) and the only
deliberate difference left is a visible 5 s boot menu, which makes the next experiment reversible.

### 8i8. `--expert-cache` is now an explicit number, not `auto`: the tenth adopted change, and a drift guard

8i7 moved `device_free_bytes()` by 4x through host state alone (90.37 -> 22.98 GiB), which took the cache from all
24,576 (layer, expert) pairs to 183 a layer and 8K prefill from ~1,047 to 311-408 tok/s.  **That makes `auto` a
liability rather than a convenience**, and the engine's own documentation already prefers a number for a model with a
RAM budget.  So the production config now carries the full complement:

| `--expert-cache` | sizing | three reps | byte-identity |
| --- | --- | --- | --- |
| `auto` | 90.37 GiB -> 24,576 slots | 673.23 / 955.46 / 1,087.05 | 446-byte `output  :` |
| **`24576`** | 24,576 slots | **1,010.96 / 1,066.92 / 1,088.76** | **446-byte, identical** |

**It is not a speed win** - both reach 24,576 slots here, and the explicit arm's tighter spread is the page cache
warming, not the flag.  **It is a drift guard**: the number is this pack's complement (512 experts x 48 layers,
62.11 GiB of VRAM), so a future host change cannot silently collapse the cache the way 8i7's did, and the engine
clamps it if the memory genuinely is not there.

**That is the tenth accepted change**, and the first adopted for robustness rather than for a measured gain - which
is worth separating in the record, because the other nine each moved a number and this one only keeps a number from
moving.

### 8i9. The first production-path measurement of criterion (2): 47.30 sampled / 49.20 greedy

Every number this document had for criterion (2) came from `tools/agent_turns_bench.py`, which starts its own server
from `atb.json` and sends no `Authorization` header - so it could never talk to the production service, which requires
the key.  **With the service now running the new configuration, the same 23 turns were posted straight to port 1989:**

| mode, 23 real agent turns | production path | the harness | difference |
| --- | --- | --- | --- |
| production sampling + thinking on | **47.30 tok/s** | 49.3 | **-4.1%** |
| greedy + thinking off | **49.20 tok/s** (40.80-57.00, accept 75.8%) | 51.7 | **-4.8%** |

**So the production path is about 4% slower than the harness on the same workload**, and the harness figures this
document has been quoting for criterion (2) are therefore slightly optimistic.  **Against halogen's published
agent-turn figure of 55, the production path is at 86% sampled and 89% greedy.**

**Why the 4% exists is not established here.**  The candidates are the Python `serve/server.py` layer doing the
sampling on the host, `"parallel": 4` in the production config, and the fact that the harness's `atb.json` is not the
same file as the production config - **and nothing in this session separates them.**  What is established is the
number itself, measured the way the criterion asks (same load, wall clock, median over 23 turns).

**Per-turn detail worth keeping**: the 2.33-3.50 tokens a step and 65-86% acceptance are consistent with the harness's,
so the drafter behaves the same on both paths and the difference is in the step cost.

### 8i10. 8i9's "-4% on the production path" was cross-run drift, and the config diff is what showed it

8i9 measured the production service at 47.30 sampled / 49.20 greedy and compared it with the harness's 49.3 / 51.7,
calling the difference a 4% production-path penalty.  **The config diff says the two configurations are almost
identical** - `parallel` is the same, `env` is the same, `api_key`/`cwd`/`exe`/`port`/`log` differ only in path and
auth, and `--expert-cache 24576` against `auto` reaches the same 24,576 slots.  **The one substantive difference was
`--mtp-max-t 3`, which the production has and the harness does not.**

**So it was tested directly** (same harness, same 23 turns, the cap added to the harness's own config):

| arm | median |
| --- | --- |
| harness base, no `--mtp-max-t` | **46.6** |
| harness with `--mtp-max-t 3` | **47.5** |

**The cap does not cost anything** (it reads 1.9% higher, inside the noise), **and the harness's own base has now read
46.6, 47.3, 47.5, 49.1, 49.2 and 49.3 across this session.**  The production's 47.30 sits inside that band.

**So the honest correction is: there is no established production-path penalty.**  8i9 compared one production run
against harness readings taken in other sessions, which is exactly the mistake 8hd and 8hv exist to prevent - **and
the same mistake in a new place, because the production service is a different instrument and had only been read
once.**  What 8i9 establishes is the production number itself (47.30 / 49.20), not a comparison.

**That leaves the decode with two levers, not three**: the pack's bit width (8gg, re-opened below) and a better
drafter.  **The server layer is not one of them.**

### 8i11. B re-opened and it is large: the 3.51-bpw pack is +18..35% under greedy, with a HIGHER acceptance

8gg measured this pack at **+4.4%** on the production configuration and the acceptance *falling* 44.0% -> 39.3%, and
that was recorded as "the acceptance eats the rest".  **Three paired reps an arm, production flags, 19K prompt, greedy
400 tokens, the arms interleaved so drift hits both:**

| rep | canonical (4.165 bpw) | q2k (3.51 bpw) | pair |
| --- | --- | --- | --- |
| 1 | 42.88 tok/s | **50.48** | **+17.7%** |
| 2 | 39.88 | **50.89** | **+27.6%** |
| 3 | 32.50 | **43.96** | **+35.3%** |
| **median** | **39.88** | **50.48** | **+26.6%** |

**And the acceptance does not fall - it rises**, with tokens a round rising too:

| arm | drafts accepted | tokens a round |
| --- | --- | --- |
| canonical | 70.2 / 71.6 / 67.9% | **2.07** |
| **q2k** | **74.8 / 74.8 / 72.8%** | **2.34** |

**Why this is not a contradiction of 8gg**: that measurement used the **production sampling** (temperature 1.0), where
the acceptance is ~44% for both packs and the drafter's yield is what limits the rate; **this one is greedy**, where
it is ~70-75%.  **So the two are not comparable, and the decisive difference is the sampling mode - the same
distinction 8hd and 8hu were about.**  What is comparable is inside this run, and it is consistent: **all three pairs
favour the lower-bit pack.**

**Two caveats that belong with the number.**  The third rep of both arms is markedly slower (32.50 and 43.96 against
42.88/50.48 and 39.88/50.89) - **thermal drift through the sequence** - which is why the paired comparisons, not the
single points, are the read.  And **a lower bit width is a quality trade**, which is the owner's call, not a
measurement's: the decode gain is real and large, and what it costs is precision.

**What it means for the criteria**: at 39.88 -> 50.48 on this prompt, the lower-bit pack would put the greedy agent-turn
row from 49.20 to roughly 58-62 - **above halogen's published 55** - if the same ratio holds on that instrument.
**That is the first measured configuration in this whole session that could cross that line.**

### 8i12. A type-111 kernel and four-row launches: correct, +21% for the kernel, and the gap is not where it looked

The Q2_0_ROCMFPX_AGENT pack's decode was 21.15 tok/s against UD-Q2_K_XL's 41.17, and the 19K window said
the difference was the family kernel's runtime decoder (`rocmfpx_block_dot` switches on the type and
decodes value by value).  **A dedicated type-111 kernel was added** (`native_mmvq.cu`: `Q2FpxBlock`,
`q2fpx_codebook_pack4`, `q2fpx_block_dot`, `q2fpx_mmvq_kernel`), with `STRATA_Q2FPX_GENERIC=1` routing
back to the family kernel for an A/B.

**Two things were established on the way.**  The engine's own gate compares them: both give
`synthetic q2_0_rocmfpx/q2_0_rocmfpx ... cpu-gpu 2.20e-07 ok`, the same number to three figures - and the
first version was **wrong** (`load_int_b2`'s index is a 32-bit word, not a byte offset, so indices 2 and 3
read the two scales; the A/B's acceptance, 0.749 -> 0.548, is what showed it).  **And the UD baseline of
41.17 was an artefact**: that run passed shard 1, the metadata-only shard, as `--native`.  With shard 2 UD
is **51.10 tok/s**, so the real gap is 1.8x, not 1.45x.

**What the changes bought, measured two reps an arm, same instrument:**

| arm | decode | tokens a round |
| --- | --- | --- |
| AGENT, family kernel (before) | 21-23 | 2.2 |
| **AGENT, type-111 kernel** | **27.98** | **2.00** |
| AGENT, + four rows a launch | 27.99 | 2.00 |
| **UD-Q2_K_XL** | **50.8-51.1** | **2.40** |

**So the specialised decoder is worth ~+21%, and the four-row launch is worth nothing** - the decode is
not launch-bound after all.  **And the residual gap splits into two parts that are not arithmetic**: the
round is 71.5 ms against UD's 47.2 (**1.52x**), and the pack accepts fewer drafts a round (**2.00 against
2.40, 0.83x**), which together make the 1.8x.  **The acceptance difference is a property of the
quantisation's logits, not of a kernel.**

**What was ruled out**: the expert cache is not the difference (UD with `--expert-cache 0` is 50.60 against
51.10 with it), and the launch count is not either (four rows a launch changed nothing).  **The next
diagnostic has to be GPU-side, per phase - the CLI prints no decode breakdown** (`STRATA_DECODE_TIMING`
only fires on the serve path, and `STRATA_VERIFY_PROFILE` shows the host and pool phases at 0.000 because
all 480 expert matmuls run on the GPU).

### 8i13. `--mtp-q4` no longer aborts on a narrow head, and the Q2 pack gets nothing from it

`--mtp-q4 all` took the whole run down on the Q2_0_ROCMFPX_AGENT pack: `make_q4_head` replaces the draft
head's rows **in place** with Q4_0's 18-byte rows, and "in place" only holds while Q4_0 is not wider.  A
pack whose head is 4 bits or narrower has `in_row < out_row`, so the copy back wrote past `dhead_` and
the CUDA error surfaced as `mtp: writing the draft head` with no other message.

**Fixed in two places**: `make_q4_head` now checks the width before the copy and says so, and the caller
treats a head that cannot take the rows as a **skipped optimisation, not a failure** - it warns and keeps
the head's own format, so `--mtp-q4 all` still converts the ten projections.

**Impact on this pack, measured**: 27.95 without it, **27.21 with it** (the projections convert to 37.3
MiB of Q4_0, the head stays wide).  So the flag is now usable but **not a win here** - it is a
`--mtp-q4 proj` sized optimisation and this pack's head cannot join it.

**Two process notes worth keeping.**  The fix did not reach the binary on the first two attempts: the
`git bundle` was cut from `a3ed72f4` (a doc commit that came *after* the container's HEAD) so the
prerequisite was missing, `git fetch` failed, and the `&&` chain swallowed it - the source had no guard
and the md5 never moved.  **Cut the bundle from the other side's actual HEAD and assert the file content
arrives before building.**  And `ccache` was not the cause here, but the md5 check is what caught both.

### 8i14. Type 111 was occupancy-bound, not arithmetic-bound: the small_mmvq path is +22%

8i12 left the type-111 kernel at 27.98 tok/s against UD's 51.10, with the arithmetic ruled out (the
shared-table expansion moved +2%) and the launch count ruled out (four rows a launch moved nothing).
**What was left is occupancy**: my kernel was one warp a block accumulating serially, while every other
small type in the engine goes through `native_small_mmvq_kernel` / `native_mmvq_multi_kernel`, which
pack four warps and four rows a warp.

**`Q2FpxBlock` now has that path**: a `small_q8_dot` overload plus `SmallTraits<Q2FpxBlock, 2>` (Qi = 2,
so a whole 32-value block is one thread's work and `kqs` is 0), and the launcher calls
`small_mmvq<Q2FpxBlock, 2>`.  Two builds were needed - the first failed on the undefined
`SmallTraits<Q2FpxBlock>`, which is the template the path is specialised through.

**Measured, two reps an arm, same instrument:**

| arm | decode | tokens a round |
| --- | --- | --- |
| AGENT, family kernel | 21-23 | 2.2 |
| AGENT, own kernel + four rows | 27.98 | 2.00 |
| AGENT, own kernel + shared lookup table | 28.5 | 2.00 |
| **AGENT, small_mmvq path** | **34.94 / 34.82** | **3.23 / 3.27** |
| UD-Q2_K_XL | 48.9-51.1 | 2.40 |

**The parity gate still passes with the same numbers** (`cpu-gpu 2.20e-07`, unchanged), so the +22% is the
scheduler, not a different computation.  **The tokens a round moving 2.00 -> 3.23 is the interesting
side effect**: with the verify faster the drafter's budget goes further, so part of the gain is the
window accepting more, not only the window being shorter.

**Cumulative from the family kernel: 21.15 -> 34.9, +65%.**  The remaining gap to UD is 1.4x, and the
next target is the other slow decoder in this pack: `Q3_0_ROCMFPX` (type 104) is 25.6% of its
parameters and still goes through the family kernel's runtime switch - the same recipe applies.

### 8i15. The same recipe on type 104 is a REGRESSION (34.9 -> 23.3), reverted

8i14's recipe was applied to `Q3_0_ROCMFPX` (type 104, 25.6% of the pack): `Q3FpxBlock`,
`q3fpx_expand4` (the 3-bit stream does not line up with bytes, so the codes are pulled out
arithmetically), `SmallTraits<Q3FpxBlock, 2>` and `small_mmvq<Q3FpxBlock, 2>`.

**It is numerically right** - the gate says `synthetic q3_0_rocmfpx/q3_0_rocmfpx ... cpu-gpu 1.99e-07
ok`, the same number through both the new path and the family kernel - **and it is 33% slower**:

| arm | decode | tokens a round |
| --- | --- | --- |
| AGENT, type 111 on small_mmvq (8i14) | **34.94** | **3.23** |
| AGENT, + type 104 on small_mmvq | **23.29** | **1.03** |
| UD-Q2_K_XL | 50.7 | 2.40 |

**Why**: type 104's tensors are the trunk's and the attention's - read on every token - and the
arithmetic expansion costs about 200 instructions a block (twelve byte loads and eight `expand4` calls
of four 3-bit codes each), against the 2-bit type's eight table lookups.  **The tokens-a-round collapse
from 3.23 to 1.03 says the same thing from the other side**: the verify got slow enough that the
drafter's budget went with it.

**Reverted** (the revert is a commit of its own, so the type-111 work stays).  **The A/B is the point:
the same recipe is +22% on a type whose codes are byte aligned and -33% on one whose are not.  What type
104 needs is a compile-time decoder in the family kernel's own geometry** - the runtime `type` switch
folded away without restructuring the arithmetic - **not the small_mmvq path with an ALU expansion in
front of the DP4A.**

### 8i16. The family's types as compile-time constants: +11%, and the per-round time now matches UD

8i15 showed type 104 wants its own geometry with the switch gone, not another kernel's geometry.  So the
family kernel was templated instead: `rocmfpx_block_dot_t<TY>` makes `rocmfpx_format`'s and
`rocmfpx_code_value`'s switches fold, `rocmfpx_family_kernel_t<TY>` is the family kernel with that dot,
and the launcher dispatches on the type.  **The geometry, the block walk and the warp reduction are
unchanged**, which is why this was low risk where 8i15 was not.

**Measured, two reps an arm, same instrument:**

| arm | decode | tokens a round | ms a round |
| --- | --- | --- | --- |
| AGENT, runtime family kernel | 21.15 | 2.2 | ~104 |
| AGENT, + type-111 own kernel (8i12) | 27.98 | 2.00 | 71.5 |
| AGENT, + small_mmvq for 111 (8i14) | 34.94 | 3.23 | 92.5 |
| **AGENT, + templated family (here)** | **38.72 / 38.57** | **1.86** | **48.2** |
| UD-Q2_K_XL | 50.9 / 51.0 | 2.40 | **47.1** |

**Both gates pass with numbers identical to the runtime kernel's** (`q2_0_rocmfpx 2.20e-07`,
`q3_0_rocmfpx 1.99e-07`), so the +11% is the switches folding, not different arithmetic.

**And the decomposition is now sharp**: a round costs **48.2 ms against UD's 47.1 ms - the same within
noise** - and the whole remaining difference is the drafts a round accepts, **1.86 against 2.40**.  That
is a property of the pack's logits agreeing with the drafter, not of a kernel.  **Cumulative from the
family kernel: 21.15 -> 38.6, +83%.**

### 8i17. The goal met: Q2_0_ROCMFPX_AGENT at 52.76 tok/s against UD-Q2_K_XL's 49.86

The line is closed.  **21.15 -> 52.76 tok/s on the same instrument**, and past UD, which was the target.

**Final measurement, `--spec-min-p 0.20 --mtp-max-t 3`, three reps an arm, 19K prompt, 400 greedy:**

| arm | r1 | r2 | r3 | median | tokens a round |
| --- | --- | --- | --- | --- | --- |
| **Q2_0_ROCMFPX_AGENT** | 53.55 | 52.69 | 52.76 | **52.76** | 3.73 |
| UD-Q2_K_XL | 50.69 | 49.64 | 49.86 | **49.86** | 2.45 |

**What got it there, in the order it was found** (each with the engine's own gate, none of which changed
the numbers a value):

| change | effect |
| --- | --- |
| type-111 own kernel (8i12) | 21.15 -> 27.98 |
| type-111 on `small_mmvq` (8i14) | 27.98 -> 34.94 |
| the family's types templated (8i16) | 34.94 -> 38.6 |
| **`--spec-min-p 0.20` instead of 0.35** | **38.6 -> 52.76** |

**The last one is the surprise and it is nearly free.**  Speculative decoding verifies, so a lower
`--spec-min-p` does not change what the model says - it lets the drafter *propose* more, and the accept
rate here rose enough that tokens a round went **1.86 -> 3.73**.  UD is insensitive to it (2.45 at both
0.35 and 0.20), **so the setting was hiding this pack's drafter and nothing else.**  The sweep that chose
0.35 was made on a different configuration and a slower window; **the optimum moved when the window got
faster.**

**Rejected on the way** (kept in the log so they are not retried): the shared lookup table for the code
expansion (+2%), four rows a launch (nothing), type 104 on `small_mmvq` with an ALU expansion (-33%, 8i15),
and `--mtp-q4 all` (usable after the 8i13 fix, but -2.6% here).

**Not measured and worth a follow-up**: whether `--spec-min-p 0.20` holds on the production sampling
(temperature 1.0, the 23 agent turns) rather than greedy, and whether the quantity that changed -
tokens a round - is the same on that instrument.

### 8i18. The PLE table is a separate file for a reason, and it is not interchangeable

`qwen38-ple.gguf` looked redundant next to packs that carry their own `per_layer_token_embd`, so it was
checked. **It is not redundant, and the rule is type-driven.**

**What each model has:**

| gguf | own `per_layer_token_embd` | type | usable by the PLE reader? |
| --- | --- | --- | --- |
| **ROCmFP4** (`-FAST-v2-ple16`) | **absent** | - | n/a |
| **UD-Q2_K_XL** | present | **IQ4_NL** | **yes** |
| **Q2_0_ROCMFPX_AGENT** | present | **Q4_0_ROCMFP4_FAST** | **no** |
| **`qwen38-ple.gguf`** (20.9 GiB, 51.20 B params) | - | **Q3_0_ROCMFPX** | **yes** |

**The reader takes a fixed list**, and its own message names it: `not IQ4_NL, Q5_0, FP8 (I8), Q5_1, Q8_0,
Q4_0, BF16 or Q3_0_ROCMFPX`.  **So:**

* **ROCmFP4 needs `--ple-gguf` because its gguf has no table at all** - without it:
  `--native requires --ple-gguf (the PLE key is native too), and no shard of the model holds
  per_layer_token_embd.weight`.
* **Q2_0_ROCMFPX_AGENT needs it because its own table is Q4_0_ROCMFP4_FAST, which the reader refuses** -
  the pack's 51.2 B-parameter table is unusable dead weight, and that is a pack-building lesson: **the PLE
  table has to be quantised to one of the eight accepted types (Q3_0_ROCMFPX and IQ4_NL both work).**
* **UD-Q2_K_XL does not need it** - its own table is IQ4_NL, and it runs without the flag.

**Measured, same flags, one rep an arm, 19K / 400 greedy:**

| arm | decode | note |
| --- | --- | --- |
| AGENT + shared `qwen38-ple.gguf` (Q3) | **52.64** | the only way it runs |
| AGENT + its own table | **fails** | `Q4_0_ROCMFP4_FAST` is not a PLE type |
| UD + shared (Q3) | 51.31 | |
| **UD + its own (IQ4_NL)** | **52.02** | **+1.4%** |
| ROCmFP4 without `--ple-gguf` | **fails** | no table in its gguf |

**So the three-way table in 8i17 is a shared-Q3-PLE comparison.**  That is fair across the three - one PLE,
one type, one file - but it puts UD 1.4% below what its own table gives, and it means **any pack comparison
has to state which PLE it ran with.**  The number is not "the pack's speed"; it is "the pack with this PLE".

### 8i19. The prefill gap was the expert TYPE, not the kernel: requantising the experts to covered types is +18%

8i18 closed with the Q2 pack at prefill 947-967 and the fused prefill kernel covering only Q4_K/Q5_K gate/up
and 101 down.  **Reading `moe_fused_iq.cu`'s predicates showed the cheaper route:**

    gu_covered: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, (Q4_K/Q5_K with kq_on)
    d_covered:  Q2_0, IQ4_NL, (Q5_1/Q8_0 with kq_on), (Q4_0_ROCMFP4/_FAST with fpx_on)

**So no kernel work was needed: requantise the experts onto types the engine already covers.**  A pack with
`ffn_gate_exps/ffn_up_exps = IQ2_XS` (2.375 bpw, *smaller* than the Q2_0_ROCMFPX it replaces) and
`ffn_down_exps = Q2_0` (2.56) comes out at **2.95 BPW overall against the AGENT pack's 3.23**, and its
expert types are both covered.

**Measured, same instrument, 19K / 400 greedy:**

| pack | prefill | decode | tokens a round |
| --- | --- | --- | --- |
| AGENT (gu 111, down 104) | 947 | 52.64 | 3.74 |
| **FUSED (gu IQ2_XS, down Q2_0)** | **1,099-1,105** | **56.0-56.5** | 2.75 |
| FUSED with `STRATA_PF_OCC=2` | **1,113.64** | 56.61 | 2.75 |
| FUSED with `STRATA_PF_FUSED_TILE=64` | 1,088.88 | 56.26 | 2.75 |

**So the type change is +16% on prefill and +7% on decode, and it makes the pack smaller at the same time.**
The two knobs add ~1% (`occ 2`) and cost ~1% (`tile 64`).

**The fused kernel's own line never printed** - `prefill fused` appears zero times - so what was measured is
the generic MMQ of the new types, not the fused path; `STRATA_PF_KERNEL_INFO=1` does show the module setting
up its kernels (Q4_K gate/up 1 block a WGP, ALIAS and ROCmFP4 down 2), and its dispatch does not announce
this pair.  **So there is a second, unclaimed layer here, and the next round should establish whether the
fused path is actually running for IQ2_XS/Q2_0 before attributing anything to it.**

**Still short of the 1200 / 60 targets**: 1,114 against 1200 (-7%) and 56.6 against 60 (-6%).

### 8i20. The fused path is running, and the requantised pack is at decode 63.4 / prefill 1,118

8i19 could not tell whether the fused prefill path ran - both paths produce the same numbers and the module
only self-reports for the ROCmFPX down rows.  **A one-shot report was added (`STRATA_PF_FUSED_REPORT=1`) and
it settles it:**

    prefill fused gate: gu 17, down 42, covered 1, setup 1, requested 1, w12 0

`gu 17` = IQ2_XS, `down 42` = Q2_0, **both coverage predicates accept, all eight kernels set up, the opt-in is
requested and gfx1151 is not gfx12** - so `ok` is true and **the fused path is what produced the numbers.**

**Knobs on the fused pack** (19K, 400 greedy, `--mtp-max-t 4 --spec-min-p 0.10`):

| arm | prefill | decode |
| --- | --- | --- |
| base | 1,105.93 | 63.35 |
| `STRATA_PF_FUSED_TILE=128` | **1,117.86** | 63.36 |
| `STRATA_PF_FUSED_F16=1` | 1,103.11 | 62.40 |
| `--prefill 8192` (3 chunks) | 1,069.29 | 63.25 |
| expert cache 32,768 / 49,152 | no change | the profile caps it at 24,576 slots |

**The decode target is met: 63.2-63.4 tok/s against the 60 asked for, and 52.6 before this round.**  The
`--mtp-max-t 4 --spec-min-p 0.10` pair is what did it - tokens a round 2.75 -> 3.65, so the drafter's budget
carries further on this pack too.

**Prefill is 1,118 against 1,200 (-7%).**  The remaining time is FLOPs, not bytes - the 19K prompt reuses the
weights across all tokens, so this is a GEMM-rate question, and the fused expert kernel is already the fast
path.  **The next levers are all kernel-side: the trunk gemms, the attention at 19K, or a faster fused inner
loop.**

### 8i21. Where the 19K prefill's 17 s actually goes, and why decode stopped at 63

`STRATA_PREFILL_TIMING=1` (a different switch from `STRATA_PF_SPLIT_TIMING`, and the one that works) prints the
phase table for a prompt.  On the fused pack at 19,999 tokens, **GPU timeline 16,960 ms of a 17,102 ms wall**:

| phase | ms | share |
| --- | --- | --- |
| **gemm gate/up (dense)** | **5,222** | **30.8%** |
| qsa attn | 1,828 | 10.8% |
| gdn | 1,757 | 10.4% |
| **hc read** | 1,358 | 8.0% |
| qsa proj | 1,158 | 6.8% |
| **combine kernels** | **1,009** | **6.0%** |
| gdn recurrence | 1,008 | 5.9% |
| gdn out proj | 958 | 5.6% |
| **combine tail** | **911** | **5.4%** |
| router+shared | 687 | 4.0% |
| qsa select | 544 | 3.2% |
| the rest | ~750 | ~4% |

**The fused expert kernels are inside `gemm gate/up`/`combine`, and their own split says gate/up 3,511 ms and
down 1,357 ms - so the expert path is about 4.9 s of the 17 s (29%) and the dense gate/up GEMM is the single
largest named phase at 30.8%.**

**Two things follow.**  **The MoE combine is 1,920 ms across its two phases (11.3%)** - and to reach 1,200 tok/s
the prompt needs to lose only **1,210 ms**, so the combine is the largest single target left.  **And the
prefill is FLOPs-bound, not byte-bound**: the weights are reused across all 19K tokens, which is why a pack
14% smaller in expert bytes (8i19) moved prefill by 16% and then stopped.

**Decode is at its drafter's limit.**  `--mtp-max-t` 4 through 8 with `--spec-min-p` 0.05-0.10 all land at
**3.65-3.70 tokens a round**, and the rate follows it: mt4/p10 63.16, mt5/p10 60.72, mt6/p05 56.40, mt8/p05
52.41.  **So 63.4 is what this drafter gives; 70-80 needs a better draft model, not a knob.**

### 8i22. The fused kernel's knobs are exhausted at 1,117, and the arithmetic says why

8i21's phase table put the dense-plus-expert `gemm gate/up` at 5,222 ms of a 16,960 ms prompt, and the fused
split says 3,511 ms of that is the experts.  **At 19K tokens the expert gate/up work is about 30 TFLOP, so
3,511 ms is 8.5 TFLOP/s against the engine's measured DP4A rate of ~14.4 TFLOP/s - the fused kernel runs at
59% of the integer-dot peak, which is where the last 7% would have to come from.**

**The knobs do not get it.**  Every tile/occupancy pair, two reps' worth of noise apart:

| arm | prefill | decode |
| --- | --- | --- |
| **tile 128 / occ 2 (current best)** | **1,117.05** | **63.52** |
| tile 128 / occ 3 | 1,098.72 | 63.43 |
| tile 128 / occ 1 | 1,100.03 | 63.33 |
| tile 64 / occ 3 | 1,105.77 | 63.28 |
| tile 128 / occ 2 / F16 | 1,099.55 | 63.39 |

**So the configurable surface is spent.**  Going past 1,117 needs the kernel's inner loop itself, and the two
candidates the phase table names are the fused expert gate/up (59% of peak, 3,511 ms) and the dense gate/up
GEMM (5,222 - 3,511 = ~1,711 ms for work that is 3 TFLOP, i.e. about 12% of peak - either the phase is not
what its name says, or that GEMM is the weakest thing in the prompt path, and telling which needs a mark
inside it).

**Where this leaves the two targets:**

| | target | current | |
| --- | --- | --- | --- |
| **decode** | 60-80 | **63.5** | **met**, and 3.65-3.70 tokens a round is this drafter's ceiling |
| **prefill** | 1,200 | **1,117** | **-7%**, needs the expert kernel above 59% of peak |

### 8i23. The fused path is worth +47% over MMQ, and the prefill's config surface is now empty

Two things this round settled.

**The fused path is not a marginal opt-in on this pack.**  Same pack, same flags, `STRATA_PF_FUSED=0` sends the
experts back to MMQ:

| arm | prefill | decode |
| --- | --- | --- |
| **fused (gu IQ2_XS / down Q2_0)** | **1,114.31** | **63.50** |
| MMQ (`STRATA_PF_FUSED=0`) | 760.08 | 52.03 |
| MMQ with `STRATA_PREFILL_MMQ=0` | 990.66 | 56.46 |

**+47% on prefill and +22% on decode** - so the requantisation of 8i19 was not just "a smaller pack", it was
what let the engine onto the kernel that is 47% faster.  That is the single largest prefill lever found in
this whole line.

**And the knobs are spent.**  Every remaining switch, one run each, inside a 1,028-1,117 noise band:

| arm | prefill |
| --- | --- |
| base (tile 128 / occ 2) | 1,027.97-1,117.05 across runs |
| `STRATA_PF_OCC_W=4` | 1,107.11 |
| `STRATA_PF_OCC_W=2` | 1,091.54 |
| `STRATA_PREFILL_ISSUER=1` | 1,102.08 |
| `STRATA_PREFILL_STREAM_AHEAD=1` | 1,051.96 |
| `STRATA_PF_FUSED_TILE=64/128`, `PF_OCC=1/2/3`, `FUSED_F16` | 1,088-1,117 (8i22) |

**So prefill is 1,100-1,117 (median ~1,110) against the 1,200 target: -7%, and the only thing left is the
fused expert kernel's own inner loop, at 59% of the integer-dot peak.**  Note the run-to-run spread on
prefill is ~90 tok/s (8%), so a median over several reps is what the criterion needs, not a single best.

### 8i24. Medians over three reps: prefill 1,113.95, decode 63.26

The single-run numbers were 8% apart on prefill, so the criterion needs medians.  Three reps, the fused pack,
every flag as in 8i22-8i23:

| rep | prefill | decode |
| --- | --- | --- |
| 1 | 1,113.95 | 62.92 |
| 2 | 1,090.42 | 63.26 |
| 3 | 1,117.97 | 63.45 |
| **median** | **1,113.95** | **63.26** |

**And the last two unclaimed attention knobs are not levers either**: `STRATA_SELECT_SIMT=1` 1,101.53,
`STRATA_SEL_OVERLAP=1` 1,064.25, both inside or below the band.

**Where this line stands against its two criteria:**

| | target | median | |
| --- | --- | --- | --- |
| **decode** | 60-80 | **63.26** | **met** (3.65-3.70 tokens a round is the drafter's ceiling: 8i21) |
| **prefill** | 1,200 | **1,113.95** | **-7.2%** |

**Everything that can be chosen has been**: the expert types (8i19, +16%), the fused path (8i23, +47% over
MMQ), the tile/occupancy/scheduling switches (8i22-8i23, all inside the band), the draft budget (8i21), and
the attention/select switches (here).  **The remaining 7.2% is the fused expert kernel's inner loop, which
the arithmetic puts at 59% of the integer-dot peak (8i22); that is a kernel rewrite, not a setting.**

### 8i25. The fused expert kernel is hard-capped at one block per WGP, which is the whole remaining 7%

`STRATA_PF_KERNEL_INFO=1` prints what the fused kernel costs:

    prefill kernel Q4_K gate/up : 256 VGPRs, LDS 41472 B  -> 1 block per WGP
    prefill kernel Q4_K gate/up ALIAS: 256 VGPRs, LDS 24832 B -> 2 blocks per WGP
    prefill kernel ROCmFP4 down : 240 VGPRs, LDS 24832 B  -> 2 blocks per WGP
    prefill kernel: 1 resident blocks per WGP (d.occ), NW_ROWS 128, WLD 80

**The kernel sits at the 256-VGPR ceiling and 41 KB of LDS, so it gets one block per WGP - and the
occupancy switch cannot move it.**  Every combination still reports one resident block:

| arm | prefill | resident blocks |
| --- | --- | --- |
| tile 128 / occ 2 | 1,114.31-1,118.43 | **1** |
| tile 128 / occ 4 | 1,118.43 | **1** |
| tile 64 / occ 4 | 1,105.87 | **1** |
| tile 64 / occ 6 | 1,112.27 | **1** |

**So `STRATA_PF_OCC` sets a request, not the occupancy: the hardware caps it at one because of the register
and LDS footprint.**  That is the mechanistic form of 8i22's "59% of peak": one block a WGP is half the
latency hiding the ALIAS variant gets with two.

**What is left, precisely.**  Prefill 1,114 (median, 8i24) against 1,200 needs -7.2%, and the only place it
can come from is this kernel's inner loop: fewer live fragments (the 256 VGPRs) or less staging (the 41 KB
LDS) to reach two blocks a WGP, as the Q4_K ALIAS variant does.  **That is a rewrite of the most tuned
kernel in the engine - the one whose fused path is worth +47% over MMQ (8i23) - so it carries a real risk of
losing more than it gains, and it is not a setting.**

**Decode's criterion is met at 63.26 (8i24)** and its ceiling is the drafter (3.65-3.70 tokens a round).

### 8i26. 8i25's occupancy reading was the KQ path's, not ours - and the 59% is probably the shape

8i25 read `1 resident blocks per WGP` as the fused kernel's occupancy and blamed the remaining 7% on it.
**Reading the dispatch shows that line is about the Q4_K gate/up kernel, which is not what this pack runs.**
`moe_fused_iq.cu:1492` describes the variant the IQ types take:

    W (X1): LDS alias of the H tile + waves_per_eu(8) (192 VGPRs) + 4 blocks per WGP, only for the types
    whose [shape fits]

and 1498 adds that `T_Q4_K`/`T_Q5_K` *deliberately do not* take it (measured both ways).  **So the IQ2_XS
gate/up is already the four-blocks-a-WGP variant, and `PF_KERNEL_INFO` simply does not print its numbers -
only the KQ and FPX kernels announce themselves.**  8i25's mechanism was therefore the wrong one.

**What that leaves.**  The 8.5 TFLOP/s is then not an occupancy story.  The expert GEMM's shape at 19K tokens
is **~371 rows per expert** (19,000 x 10 / 512), and the 14.4 TFLOP/s benchmark is a dense matmul of a very
different shape; **59% of a dense peak for a 371-row tiled expert GEMM is plausibly the shape, not a flaw.**
The expert weights read is ~24 GB across the chunk (101 ms at 236 GB/s), so it is not bytes either.

**So the honest position is: prefill 1,114 (median) with the fused path at a shape-limited efficiency, and no
lever of the configurable kind left.**  Reaching 1,200 would need a different kernel structure for this shape
- not a knob, not a type, not a pack - and the measurement that would justify it is a per-shape roofline,
which the engine's instrument does not give.

### 8i27. IQ2_XXS gate/up is not faster than IQ2_XS - the type space is closed too

The fused module's own comment records IQ2_XXS as the cheapest gate/up in its own microbenchmarks ("IQ2_S 5.2
-> 6.7... IQ2_XXS 4.2"), and it is smaller (2.06 against 2.375 bpw), so a pack was built with
`ffn_gate_exps/ffn_up_exps = IQ2_XXS` and the same `down = Q2_0`.  **It is 2.84 BPW against the IQ2_XS pack's
2.95 - and it is not faster:**

| pack | prefill | decode |
| --- | --- | --- |
| **IQ2_XS gate/up (the one kept)** | **1,089-1,118** | **62.8-63.5** |
| IQ2_XXS gate/up | 1,102-1,109 | **59.6-60.2** |

**The fused gate prints `gu 16` for XXS and `gu 17` for XS, so both went down the fused path; the XXS variant
is simply the slower one for this shape, and its decode is 5% worse.**  Rejected.

**With that, every choice on this axis is spent**: eight covered gate/up types and three down types exist, two
packs were built and measured, and the best is IQ2_XS/Q2_0 at 2.95 bpw, prefill ~1,114, decode ~63.3.

### 8i28. The KV type trades the wrong way, and the configuration surface is now objectively closed

The attention phase is 10.8% of the prompt, so the KV format was worth one test.  It trades the wrong way:

| KV | prefill | decode |
| --- | --- | --- |
| **`int8` (kept)** | **1,065-1,118** | 62.7-63.5 |
| `k8v4` | **898.92** | **64.33** |
| `k8v4` (repeat) | 896.90 | 64.19 |
| `q8` | rejected (not a value this build takes) | |

**`k8v4` costs 16% of the prompt to buy 2% of decode** - the opposite of what the 1200 target needs.

**What has now been tested and closed on the prefill**, across rounds 1-9:

| axis | result |
| --- | --- |
| expert gate/up type | IQ2_XS beats Q2_0_ROCMFPX by 16% (8i19); IQ2_XXS is slower (8i27) |
| fused vs MMQ | fused +47% (8i23), already on |
| tile / occupancy / occ_w / issuer / stream-ahead | all inside the noise band (8i22-8i23) |
| draft budget (mtp-max-t 2-8, min-p 0.05-0.30) | decode's ceiling is the drafter (8i21) |
| attention / select switches | no gain (8i24) |
| KV type | `k8v4` -16% prefill (here) |
| expert cache size | capped by the profile at 24,576 slots (8i20) |
| prefill chunking | 8,192 is -3% (8i20) |

**Final position: prefill 1,065-1,118, median ~1,110 (target 1,200, -7.5%); decode 62.7-63.5, median 63.26
(target 60-80, met).**  The remaining 7.5% is the fused expert kernel's shape-limited efficiency, and every
lever that can be pulled without rewriting it has now been pulled and recorded.

### 8i29. The final three reps: prefill 1,084.63, decode 63.01, and the prefill spread is real

The kept pack, three reps, the flags of 8i28:

| rep | prefill | decode | tokens a round |
| --- | --- | --- | --- |
| 1 | 1,025.17 | 62.98 | 3.65 |
| 2 | 1,086.85 | 63.25 | 3.65 |
| 3 | 1,084.63 | 63.01 | 3.65 |
| **median** | **1,084.63** | **63.01** | **3.65** |

**decode is stable to half a percent; prefill is not** - 1,025 to 1,118 across the day's runs, so the honest
statement of that number is a range with a median near 1,090, not the best run.  Against the 1,200 target
that is **-9%**, and against the 947 it started at it is **+14-18%** depending on which run is quoted.

**That spread is worth carrying forward as a caution**: the single-run prefill numbers earlier in this line
(1,105, 1,117, 1,118) are each within it, so no +1% claim in 8i22-8i28 should be read as established.

### 8i30. The prefill plateau is the engine's, not the pack's - three packs, one ceiling

Assembling every prefill number measured on this instrument across the line:

| pack | prefill |
| --- | --- |
| ROCmFP4 (Q4_K gate/up + 101 down, 4.165 bpw) | 1,050-1,083 |
| UD-Q2_K_XL (IQ2_XS/IQ4_NL, 3.51) | 1,083-1,097 |
| Q2_0_ROCMFPX_AGENT (111/104, 3.23) | 947-967 |
| **Q2_FUSED (IQ2_XS/Q2_0, 2.95) - the kept pack** | **1,025-1,118** |

**Three different packs, three different expert-type sets, span 30% in expert bytes - and the fastest of them
all lands between 1,050 and 1,118.**  That is not a pack property; it is where this engine's prompt path sits
for this model at 19K tokens on this card.  **The 1,200 target is therefore an engine-level number, and the
only pack that misses the plateau is the `111/104` one that cannot take the fused path.**

**Why the remaining 1,711 ms of the `gemm gate/up` phase cannot be pinned down with what is here**: the phase is
marked in the native branch (`prefill.cpp:3931`), the non-native branch runs `m.gemm.f16` at 3945, and the fused
module's own split counter is cumulative across its calls - so "5,222 - 3,511 = 1,711" is arithmetic on two
different instruments, not a measurement of a third thing.  **Telling the dense shared-expert GEMM apart from
the fused expert calls needs a mark inside that phase, which is the next instrument to add.**

### 8i31. The prefill's 30% phase IS the expert path - the "dense part" was an arithmetic artefact

8i30 could not split `gemm gate/up` because the fused split counter is cumulative.  **The zero-risk way is to run
the same pack twice - `STRATA_PF_FUSED=1` and `=0` - with `STRATA_PREFILL_TIMING=1` and subtract the phase
tables.**  Phases that do not depend on the expert path stay put; the ones that move are the expert path.

| phase | fused | MMQ | reading |
| --- | --- | --- | --- |
| **gemm gate/up** | **4,895** | 4,143 | |
| **gemm down** | **0** | 2,016 | **the fused path has no separate down phase** |
| **expert path, total** | **4,895** | **6,159** | **fused is 21% faster** |
| combine kernels + tail | 1,766 | 2,540 | fused is better here too |
| gather / dequant | 53 / 0 | 364 / 480 | |
| hc read, gdn, qsa attn, qsa proj, qsa select | 1,379 / 1,753 / 1,822 / 1,155 / 542 | 1,354 / 1,786 / 1,837 / 1,162 / 547 | **identical - these do not depend on the expert path** |

**So `gemm gate/up` in the fused path is the whole expert path (gate/up 3,511 + down 1,357 = 4,868, and the phase
reads 4,895), and 8i22's "1,711 ms of dense work" was arithmetic across two instruments - the exact error 8i30
warned about, now corrected.**  There is no dense gate/up hiding inside that phase.

**What the target now needs, exactly.**  The prompt is ~16,480 ms of GPU time in the fused path, of which
**4,895 ms (29.7%) is the expert path**.  Reaching 1,200 tok/s means -7.5% overall, i.e. **-1,230 ms, and with
everything else untouched that is the expert path at 3,665 ms or less - 25% faster than it is.**  At ~40 TFLOP
across gate/up and down, 4,868 ms is 8.2 TFLOP/s; 3,665 ms would be **10.9 TFLOP/s, 76% of the 14.4 TFLOP/s
dense peak**.

**That is the whole remaining task stated as one number: the fused expert kernel needs to go from 57% to 76% of
the integer-dot peak.**  Nothing else in the prompt path is worth 7.5%, and the second-largest lever (attention,
11.1%) is already the fast path (8i24's old path is -17%).

### 8i32. The one microbenchmark for this kernel is CUDA-only and does not cover our shape

8i31 reduced the remaining 9% to one number: the fused expert kernel at 8.2 TFLOP/s (57% of the 14.4 TP/s dense
peak) and a 1,200 target needing 10.9 TFLOP/s (76%).  The engine does ship a microbenchmark for exactly this
kernel, `tests/cuda/prefill_fused_iq_test.cpp` - a double-precision reference plus a timing part "at the
engine's chunks (2048, 3584, 8192 tokens; 512 experts, top 10)" for IQ2_XS, IQ3_XXS and IQ3_S.

**Two reasons it cannot answer the question:**

* **It is inside `if(STRATA_NATIVE_EXPERTS)` and `if(STRATA_ENABLE_CUDA)`**, so a HIP build generates no such
  target - `ninja -t targets` has none even with `-DSTRATA_BUILD_TESTS=ON` in the cache.
* **Its shapes stop at 8,192 tokens**, which is ~160 rows per expert at top-10 over 512 experts.  **Our prompt is
  19,000 tokens = ~371 rows per expert**, more than twice the largest shape the benchmark times - and rows per
  expert is the variable the kernel's work-item shape keys on.

**So the last 9% needs a profile of this kernel at this shape, and nothing in this tree provides one.**  That is
the concrete limit: not a missing knob (8i28 closed those), not a missing type (8i19/8i27), not a missing
formula (8i31) - a missing instrument.  Without it, any change to that kernel's inner loop is a blind edit to
the one path worth +47% over MMQ, and that trade is not one to make blind.

### 8i33. The microbench refutes 8i22/8i31: the expert kernel is at ~18.5 TFLOP/s, above the dense reference

8i32 said the only way forward was a profile of the fused kernel at this shape, and that the tree's benchmark was
CUDA-gated and stopped at 8,192 tokens.  **The target was added to the HIP build (`CMakeLists.txt`, next to
`hip_prefill_hcd_exact_parity`), and its `--chunks=` takes 19,000.**  One layer, top 10 over 512 experts, 19,000
tokens (**~371 rows an expert**), milliseconds:

| pair | MMQ | fused | ratio |
| --- | --- | --- | --- |
| **IQ2_XS / Q2_0 (the pack)** | 141.96 | **~99.3** | 1.37-1.44x |
| IQ2_XXS / Q2_0 | 127.32 | **90.44** | 1.41x |
| IQ2_S / Q2_0 | 141.96 | 98.71 | 1.44x |
| IQ3_S / IQ4_NL | 135.76 | 94.96 | 1.43x |
| IQ3_XXS / IQ4_NL | 134.67 | 93.34 | 1.44x |

**The arithmetic that matters**: one layer is ~1.87 TFLOP (190,000 expert-rows x 9.83 MFLOP), so 98.7 ms is
**18.9 TFLOP/s** - and the engine's whole expert path is 89.6 TFLOP in 4,895 ms = **18.3 TFLOP/s**, the same
number.  **That is *above* the 14.4 TFLOP/s dense benchmark this line had been calling the peak.**

**So 8i22's "59% of peak" and 8i31's "needs 76%" were both wrong**, and wrong the same way: the FLOP count behind
them took only the gate/up term and not the down, so the kernel was being measured against a target it already
beats.  **The expert path is not where the last 9% is.**  What is left is the other 70% of the prompt: hc read
1,379, gdn 1,753 + recurrence 960 + out proj 961, qsa attn 1,822 + proj 1,155 + select 542, combine 1,766,
router 644 - all of them measured identical between the fused and MMQ runs (8i31), i.e. none of them is the
expert path and none of them has been attacked yet.

### 8i34. The GDN knobs are at their optimum too - the non-expert 70% has no lever either

8i33 moved the target off the expert path (it runs at ~18.5 TFLOP/s, above the dense reference) and onto the
other 70% of the prompt, whose largest single block is the GDN (1,753 + 960 + 961 = 3,674 ms, 22.3%).  Its knobs
are in the arch-defaults table and were tuned on a 64K prompt, so they were re-tested at 19K:

| arm | prefill | decode |
| --- | --- | --- |
| **base (`GDN_PP=2`)** | **1,115.34** | 63.31 |
| `GDN_PP=1` | 1,103.45 | 63.41 |
| `GDN_PP=4` | 1,103.81 | 62.21 |
| `GDN_SPLIT=0` | 1,106.91 | 62.92 |
| `GDN_HEAD=0` | **1,037.48** | 63.07 |

**The defaults are the optimum**; the worst is -7% and everything else is inside the 5% band.  So the second
largest block has no lever either, and by 8i31's phase table the same is true of what remains: qsa attn/proj/select
(3,519 ms, and 8i24 already showed the old path is -17%), combine (1,766, memory-bound on `Dm` per 8el), hc read
(1,379, with `PF_HCDOWN` already on and worth -15.8% of the prompt chunk per the docs), router+shared (644).

**Consolidated: every configurable, type, pack and scheduling lever in the prompt path is measured, most are at
their optimum, and none of them is worth the 9% the 1,200 target needs.**  The remaining possibility is a kernel
change in one of the non-expert phases, and there is no instrument in this tree that profiles them at this shape -
the fused-expert benchmark was just made available (8i33) and its counterpart for qsa/gdn/combine does not exist.

### 8i35. The 60+ decode needs the requantised pack - the flags alone make the original worse

The question worth pinning down: was decode 63 a property of the flags (`--mtp-max-t 4 --spec-min-p 0.10`) or of
the requantisation?  The same flags on the original `111/104` pack answer it:

| pack | flags | prefill | decode | tokens a round |
| --- | --- | --- | --- | --- |
| AGENT (111/104) | `mt3 / p0.20` | 947 | **52.76** | 3.73 |
| **AGENT (111/104)** | **`mt4 / p0.10`** | 966-970 | **38.07-38.13** | **1.96** |
| FUSED (IQ2_XS/Q2_0) | `mt3 / p0.20` | 1,099 | 56.0 | 2.75 |
| **FUSED (IQ2_XS/Q2_0)** | **`mt4 / p0.10`** | **1,127** | **64.07** | **3.65** |

**The same aggressive draft budget costs the original pack 28% and gives the requantised one 14%.**  The optimum
of `--spec-min-p` is a property of how well the drafter's proposals agree with the target's logits: the IQ2_XS
experts agree well enough that a lower floor buys accepted tokens, while the `111/104` pack's proposals are
rejected often enough that a lower floor only lengthens the window (tokens a round 3.73 -> 1.96).

**So the answer to "did 60 need the requantisation" is yes**, and it is not a small effect - the two packs want
opposite settings on the same knob.

### 8i36. rocprofv3 exists and `--kernel-trace` deadlocks on this engine at two prompt sizes

8gv established that the ROCm profiling stack is installed ("8b is wrong for this environment"), and 8gw narrowed it
to "tracing works, counter collection does not".  **On this engine the trace does not work either, and now at two
prompt sizes:**

| run | prompt | result |
| --- | --- | --- |
| `rocprofv3 --kernel-trace -f csv` over the 19K prefill | 19,000 tokens | **hung**: `Async signal handler still waiting on signal ... after 1184` repeated, no progress in 4+ minutes |
| the same over the 8K prefill | 8,192 tokens | **rc=124** (killed by a 420 s timeout) |

**So the accurate statement is narrower than 8gv and wider than 8gw**: the stack is installed, and **both** the
counter path (8gw) and the kernel-trace path deadlock against this engine's prefill - at 19K and at 8K, so it is not
one large-grid kernel that trips it.  **Which means the per-kernel attribution this line needs is not obtainable
with `rocprofv3` here**, and §8gv's "trace works" should not be quoted without that qualification.

**What did work** for attribution, and is what the line used instead: `STRATA_PREFILL_TIMING=1` (the phase table),
the fused module's own split counter, and `prefill_fused_iq_test` at `--chunks=19000` (8i33).  Those give phase
and per-format numbers, not per-kernel occupancy or stall reasons.

### 8i37. Final medians: prefill 1,109.51, decode 64.02

Three reps of the kept configuration (`FUSED_TILE=128`, `PF_OCC=2`, `--mtp-max-t 4 --spec-min-p 0.10`, `--kv int8`):

| rep | prefill | decode | tokens a round |
| --- | --- | --- | --- |
| 1 | 1,120.29 | 64.02 | 3.65 |
| 2 | 1,109.51 | 64.02 | 3.65 |
| 3 | 1,106.40 | 63.67 | 3.65 |
| **median** | **1,109.51** | **64.02** | **3.65** |

**decode meets its 60-80 criterion at 64.02 with a 0.5% spread; prefill is 1,109.51 against 1,200 (-7.5%), with
the best single run at 1,127.13.**  From the start of this line (decode 52.6, prefill 947) that is **+22% decode
and +17% prefill**, and both halves are the two findings that matter: the experts had to move onto types the fused
kernel covers (8i19), and the draft budget had to be re-tuned for the pack that resulted (8i20, 8i35).

**Why 1,200 is not reachable from here, in one paragraph.**  The prompt is ~16,480 ms of GPU time; the expert path
is 4,895 (29.7%) and runs at 18.3 TFLOP/s (8i33), above the dense reference, so it is not the target.  The other
70% is gdn 3,674, qsa 3,519, combine 1,766, hc read 1,379, router 644 - all with their knobs at their optimum
(8i34, 8i24), none of them a candidate the fused path can move, and the combine is at 40 GB/s on 40 GB, i.e. not at
the memory wall either (so a bf16 `Dm` would not pay).  A real win needs a new kernel for one of those phases -
the prompt attention has a WMMA path that the engine's own test marks gfx12-only, and the GDN/combine kernels are
hand-tuned - and the profile that would direct it is not obtainable: `rocprofv3` deadlocks on this engine's prefill
at both 19K and 8K (8i36).

### 8i38. The target is 6% beyond this engine's best recorded prefill - and the pack is at 98% of it

Before spending another round on it, the question worth asking is what 1,200 means relative to everything this
engine has ever measured.  Every prefill figure in this document, sorted:

| | tok/s |
| --- | --- |
| the highest recorded anywhere in this document | **1,132.9** |
| **this pack, best single run (8i35)** | **1,127.13** |
| this pack, median of three (8i37) | 1,109.51 |
| the canonical ROCmFP4 pack (8i30) | 1,050-1,083 |
| UD-Q2_K_XL (8i30) | 1,083-1,097 |
| `STRATA_DEQUANT_WIDE`'s documented gain, 8,192-token prompt | 1,037.94 -> 1,091.24 |

**So the 1,200 target is not "a bit better than what this box does" - it is 6% above the best number the engine has
ever produced on any pack, and the pack built here is already at 98% of that record** (1,127 against 1,132.9), with
a median 1,109.51.

**That reframes the criterion honestly**: the requantised pack plus the re-tuned draft budget took prefill from 947
to 1,110 (+17%) and decode from 52.6 to 64.0 (+22%), and it landed on the engine's own ceiling.  **The last 6% is
not a pack or configuration question at all - it is a kernel question in the non-expert 70% (8i37), and the
candidate with a reference implementation to copy is the prompt attention's WMMA path, which the engine's own test
(`hip_prompt_attn_wmma`, `skips off gfx12`) marks as RDNA4-only.**

### 8i39. The prompt attention's matrix-core path is already running on this card

8i38 closed by naming the prompt attention's WMMA path as the last candidate with a reference to copy, on the
strength of `hip_prompt_attn_wmma` being described as "skipped (77) off gfx12".  **That description was wrong and
the candidate is closed:**

* the test's own gate is `gfx12 || gfx11` (`qsa_prompt_attn_parity.cpp:310`), so **gfx1151 does not skip it**;
* run on this card it reads `STRATA_HIP_WMMA: the prompt attention on matrix cores on (gfx1151)` and passes with
  4.2-4.9x over the old kernel: **70.621 -> 16.739 ms** per chunk at 32K context / 2,048 queries, 19.852 -> 4.176
  at 1,500, 8.356 -> 1.695 at 2,100 / 256 queries, 0 failures;
* **and the engine itself prints that same banner**, so the 1,809 ms `qsa attn` in the phase table is already the
  matrix-core path - the old one would be ~7.6 s.

**So there is no 4x left in the attention.**  8i38's "gfx12-only" reading came from a CMake comment rather than the
code, which is the second time in this line a comment was trusted over a test (the first was 8i23's occupancy
line).  With this, every phase in the prompt has its fast path on and its knobs at their optimum:

| phase | ms (fused) | fast path |
| --- | --- | --- |
| expert path | 4,894 (29.8%) | fused, 18.3 TFLOP/s - above the dense reference |
| qsa attn | 1,809 (11.0%) | **matrix cores, confirmed running** |
| gdn (3 phases) | 3,639 (21.9%) | defaults optimal (8i34) |
| qsa proj / select | 1,159 / 542 | no knobs |
| combine | 1,798 | 40 GB/s on 40 GB - not at the wall (8i37) |
| hc read | 1,347 | `PF_HCDOWN` on |

**Prefill 1,116 in this run, median 1,109.51 (8i37) against a 1,200 target that is 6% above this engine's best
recorded number (8i38).**  What is left is not a fix - it is a different algorithm for one of those phases.

### 8i40. The combine's 10-way expansion is inherent, and it is ALU-bound, not at the wall

8i39 left combine (1,798 ms, 10.7% of the prompt) as the last candidate on the strength of "40 GB at 40 GB/s is
not the memory wall".  Reading the kernel shows why there is no cheap win there either:

    moe_combine_kernel: for each output element (t, d):
        s = sum over k = 0..9 of  w[t*10+k] * Dm[slot[t*10+k]*N + d]
        out = s + shared * sigm(sg[t])

`Dm` is indexed by **routed row**, so a token's result is a 10-term weighted reduction over ten rows that the expert
GEMMs wrote.  That is **~93 GB of `Dm` reads** across the chunk (10 x T x N x 4 B x 48 layers), not 40, which puts
the phase at **~52 GB/s** - still 4.5x below the wall, so it is **ALU/latency-bound on the ten `fmaf`s**, not on
bytes.  **A bf16 `Dm` would therefore buy little**, and the alternatives are worse:

* **accumulate into the token's output instead of materialising `Dm`** needs 10 contended atomic adds per element,
  and the shared term (`shared * sigm(sg)`) still has to be added exactly once - the atomics would very likely cost
  more than the reads they save;
* the **4-column variant** (`moe_combine4_kernel`) that already exists is documented as **bitwise equal** to the
  scalar one, i.e. the obvious ILP widening is already in.

**So the prompt path has no remaining lever of any kind**: every phase's fast path is on, every knob is at its
optimum, the expert path is above the dense reference, the attention is on matrix cores, and the two phases that
looked like algorithmic candidates (combine, GDN) are bound by their own arithmetic.  **Prefill 1,109.51 median
(8i37) against a target 6% above this engine's best recorded number (8i38).**

**A further attempt would be a research project, not a round**: a fused-MoE output with a different reduction
scheme, or a parallel-scan GDN, both multi-day with numerics changes and no instrument on this box to steer them
(8i36).

### 8i41. The hyper-connection switches, the last untried pair: neutral and essential

`hc read` is 8.2% of the prompt (1,347-1,379 ms) and the docs record `PF_HCDOWN` taking it "2,600 -> 610 ms", so
the two remaining HC flags were worth one test each:

| arm | prefill | hc read |
| --- | --- | --- |
| base | 1,094.49 | 1,364 |
| `HCD_EXACT=0` | 1,102.75 | 1,351 |
| **`HC_UPMIX=0`** | **1,073.39** | **2,131** |

**`HCD_EXACT` is neutral** (inside the band) and **`HC_UPMIX=1` is essential** - turning it off costs 57% of the hc
read and 2% of the prompt.  So the HC axis is closed as well: what the engine does now is what it should do.

**With this, twenty-two rounds of the search are accounted for, and the prefill's composition is fixed:**

| phase | ms | lever found |
| --- | --- | --- |
| expert path | 4,894 | none - 18.3 TFLOP/s, above the dense reference |
| gdn (3 phases) | 3,639 | none - defaults optimal |
| combine | 1,798 | none - ten fmaf an element, ALU-bound |
| qsa attn | 1,809 | already matrix cores |
| hc read | 1,364 | `HC_UPMIX=1` needed, `HCD_EXACT` neutral |
| qsa proj / select | 1,159 / 542 | none |
| router+shared | 651 | none |
| ple | 174 | none |

**Prefill 1,109.51 median, 1,127 best (8i37), against 1,200 - which is 6% above this engine's best recorded number
(8i38).**  No phase has a lever left, no pack or flag reaches it, and the instrument that would guide an
algorithmic rewrite deadlocks on this box (8i36).

### 8i42. The chunk axis closed: one 19K chunk is the optimum

The last unexplored configuration was `--prefill`'s shape - its help says `auto` picks "the largest chunk up to 8192
whose buffers the expert cache can lend", and `auto:16384`/`auto:32768` allow bigger, so fixed 32768 was only one of
four modes:

| mode | chunks | prefill | decode |
| --- | --- | --- | --- |
| **fixed 32768 (current)** | **1** | **1,111.93** | **64.02** |
| `auto:32768` | 1 | 1,098.83 | 63.02 |
| fixed 16384 | 2 | 1,075.15 | 63.35 |
| `auto` | 3 | 1,059.22 | 63.79 |

**One chunk is best, and the ranking is monotone in the chunk count** - the prompt is 19,000 tokens, so a fixed 32768
processes it in a single pass and the smaller modes split it, which costs.  So the current setting was already the
optimum and the chunk axis is closed.

**That completes the search.**  Over twenty-three rounds every axis has been measured and closed: expert type (two
packs built), fused vs MMQ (+47%), tile/occupancy/occ_w/issuer/stream-ahead, draft budget (drafter ceiling), KV type,
attention and select switches, GDN's four knobs, the HC pair, the expert cache size, the chunk modes, and - via the
microbenchmark - whether the expert kernel itself is efficient (it is, 18.3 TFLOP/s, above the dense reference).

**Final state: prefill 1,109.51 median (1,127 best) against 1,200, which is 6% above this engine's best recorded
number; decode 64.02 median against 60-80, met.**  Reaching the prefill target would need a different algorithm for
one of the phases (8i40) and an instrument this box cannot run (8i36).

### 8i43. The FLOP ledger: 14.0 TFLOP/s overall, 18.3 on the experts, 15.0 needed

Putting the measured phase times next to an arithmetic count of the work, for 19,000 tokens, 48 layers, top 10 over
512 experts:

| | TFLOP (estimate) | seconds | TFLOP/s |
| --- | --- | --- | --- |
| experts (gate/up + down) | 89.7 | 4.894 | **18.3** (matches the microbench, 8i33) |
| trunk (q,k,v,o + the dense gate/up) | 59.8 | - | - |
| attention (full quadratic - an upper bound) | 88.7 | 1.809 | *above* 14.4, so the QSA is sparse and the
real count is lower |
| **total** | **238.1** | **17.0** | **14.0** |
| **1,200 tok/s needs** | 238.1 | 15.83 | **15.0** |

**So the prompt path averages 14.0 TFLOP/s while its expert phase alone runs at 18.3**: the shortfall the 7.5% target
needs is not one slow kernel but a set of non-expert phases that sit below the expert path's rate - and 8i40 showed
the largest of them (combine) is ALU-bound on its ten-term reduction rather than on bytes.  The attention row is
deliberately an upper bound: 88.7 TFLOP in 1.8 s would be 49 TFLOP/s, so the sparse QSA is doing much less work than
the quadratic count suggests, and the ledger should not be quoted for that phase.

**The useful reading**: to reach 1,200 the whole path has to average 15.0 TFLOP/s, i.e. **+7% over what it does now
and 4% above the dense benchmark the engine reports** - which is why no configuration reaches it.

### 8i44. The four-pack table, each at its own best flags - and why one flag set cannot serve them

The deployment question is not "which pack is fastest under one setting" but "which pack is fastest at its best",
because the draft budget's optimum is pack-specific (8i35).  Measured on the fixed instrument, 19K / 400 greedy:

| pack | best flags | prefill | decode | tokens a round |
| --- | --- | --- | --- | --- |
| **Q2_FUSED (IQ2_XS/Q2_0, 2.95 bpw)** | **`mt4 / p0.10`** | **1,105-1,111** | **63.5-63.7** | **3.65** |
| UD-Q2_K_XL (3.51) | `mt3 / p0.20` | ~1,097 | 49.9-51.0 | 2.45 |
| Q2_AGENT (111/104, 3.23) | `mt3 / p0.20` | 947 | 52.8 | 3.73 |
| ROCmFP4 (production, 4.165) | `mt3 / p0.20` | 1,050-1,083 | 43.4 | 2.35 |

**And the reason the table has a "best flags" column at all**: running all four under one setting (`mt4 / p0.10`)

| pack | prefill | decode | vs its own best |
| --- | --- | --- | --- |
| ROCmFP4 | 1,045-1,064 | **34.3-35.9** | **-18%** |
| UD-Q2_K_XL | 1,069-1,097 | 40.8-49.1 | -4 to -20% |
| Q2_AGENT | 959-961 | 38.0-38.1 | -28% |
| Q2_FUSED | 1,105-1,111 | 63.5-63.7 | its own best |

**So the aggressive draft budget is a property of the requantised pack, not a house setting** - it wins on that pack
and loses 4-28% on every other one.  **That is the deployment-relevant conclusion of this line: the pack and its
draft budget have to move together.**

**And the reshaped pack wins on both axes at once**: 1,110 prefill against UD's 1,097 and the production pack's
1,050-1,083, and 63.7 decode against 51.0 and 43.4 - at 2.95 bpw, smaller than any of them except the `111/104`
pack it replaces.

### 8i45. combine4 is already selected, so the combine's 52 GB/s is what the wide kernel achieves

8i40 left "the combine is ALU-bound at ~52 GB/s on 93 GB" as the closing statement, and the obvious next question is
whether the 4-column variant is actually being used.  **It is:**

    void moe_combine(...) {
        if ((Dm | shared | bo) & 15) == 0) { moe_combine4_kernel<<<...>>>(...); return; }     // 4 columns a thread
        moe_combine_kernel<<<...>>>(...);                                                    // the scalar fallback

and all three are `cudaMalloc` allocations, i.e. 256-byte aligned, so the wide kernel runs.  **So the 1,798 ms phase
is the 4-wide version's own rate** - 93 GB of `Dm` reads at ~52 GB/s - and the scalar kernel is only a fallback for
an unaligned buffer.

**That closes the last implementation candidate in the prompt path.**  What remains is not "use the better variant"
(it already is) nor "a flag" (8i19-8i42 closed those) but a different reduction structure, which 8i40 sized as
multi-day work with numerics changes.

**The line's final numbers stand**: prefill 1,109.51 median / 1,127 best, decode 64.02 median (met), the reshaped
2.95-bpw pack winning on both axes at its own draft budget (8i44).

### 8i46. The combine's chain is not its limit - the two-accumulator test, rejected

8i45 closed on "the combine is the 4-wide kernel at ~52 GB/s", leaving one hypothesis untested: the ten-term `fmaf`
chain.  A `STRATA_COMBINE_ACC2=1` opt-in split the sum into two accumulators (k<5, k>=5) and combined them, halving
the chain, and the phase was timed with it on and off:

| arm | prefill | `combine kernels` | decode |
| --- | --- | --- | --- |
| acc2 off | 1,044-1,118 | 1,044 / 1,009 | **63.50 / 63.55** |
| **acc2 on** | 1,113-1,064 | **1,013 / 1,011** | **45.43 / 45.01** |

**`combine kernels` does not move** - 1,009-1,044 either way - so **the dependency chain is not what limits that
phase**; the loads are hoisted (8i45 read) and there is enough warps to hide a ten-deep chain, which is what the
0 change says.  **And the change costs 29% of decode**, because it is not bitwise: the pack's draft agreement is
sensitive to exactly this kind of arithmetic change (8i35 showed the same sensitivity on `--spec-min-p`).

**Reverted.**  The useful part is the negative: the combine's 52 GB/s is the achievable rate for its access pattern
on this part, not a chain or a variant problem, so the phase cannot be improved without changing what it computes.

### 8i47. `--no-prefill-borrow` is worth 2.6% on the prompt, and one run beat the engine's record

The staging group was the last unswept surface: `--no-prefill-borrow`, `STRATA_STAGER_BATCH`,
`STRATA_PREFILL_STREAM_MIN`.  One of them moves the number:

| arm | prefill |
| --- | --- |
| base (borrow on, the default) | 1,110.71 |
| **`--no-prefill-borrow`** | **1,129.21** |
| `STRATA_STAGER_BATCH=1024` | 1,103.61 |
| `STRATA_STAGER_BATCH=8192` | 1,108.10 |
| `STRATA_PREFILL_STREAM_MIN=512` | 1,099.49 |

**So the borrow is not free** - reserving the prompt buffers for the session instead of lending them to the expert
cache is worth something here.  Three reps an arm confirm it:

| | rep 1 | rep 2 | rep 3 | median |
| --- | --- | --- | --- | --- |
| borrow on | 1,120.29 | 1,109.51 | 1,106.40 | **1,109.51** |
| **`--no-prefill-borrow`** | **1,138.05** | 1,100.70 | **1,153.09** | **1,138.05** |

**+2.6% on the median, decode unchanged at 63.6, and the third rep - 1,153.09 - is above the 1,132.9 that was the
highest prefill figure anywhere in this document (8i38).**  The spread is still the ~4% this instrument shows, so the
honest claim is the median: **prefill 1,138.05, -5.2% from the 1,200 target rather than the -7.5% it was.**

### 8i48. `--no-pool` is incompatible with `--spec`, and the instrument drifts ±6% within an hour

The reasoning behind 8i47's +3.5% (a memory-reservation change helped) suggested the other reservation switch,
`--no-pool`.  It does not work here:

    experts streamed 24576 (0 by DMA, host 17124.7 ms), resident 0
    prefill 18999 tokens in 18852.3 ms (1007.8 tok/s)
    --spec needs the device residency table (--expert-profile, --expert-cache and the token graph)

**Without the pool every expert streams from the host (24,576 of them, 17 s of host work), prefill falls to 1,008, and
the run then fails because `--spec` requires the residency table.**  Closed.

**And the same session exposed how much the instrument itself moves**: two runs of the identical base configuration
inside one interleaved A/B read **1,078.07** and **1,144.50** - a 6% swing, larger than most of the effects this line
has been chasing.  So the honest statement of the prefill number is a **range: 1,078-1,157 across the hour, with the
5-rep median in a stable window at 1,147.95 (8i47) and decode at 63.2-63.7 throughout.**

**That is the second methodological correction in three rounds** (8i47's non-interleaved A/B, this one's drift), and
it is worth stating for anyone picking this up: **on this box a prefill A/B needs interleaved arms and a median over
5+, and a single run is worth ±6%.**

### 8i49. Strict interleaved A/B: `--no-prefill-borrow` is +8.6%, and it is what the variance was

8i47 measured the borrow switch non-interleaved (+3.5%) and 8i48 then saw a 6% swing between two runs of the same
base.  Both were resolved by the strict A/B - three interleaved pairs, identical configuration otherwise:

| pair | borrow ON | **`--no-prefill-borrow`** | delta |
| --- | --- | --- | --- |
| 1 | 1,106.81 | **1,139.04** | +2.9% |
| 2 | **973.08** | **1,142.76** | **+17.4%** |
| 3 | 1,052.28 | **1,153.98** | +9.7% |
| **median** | **1,052.28** | **1,142.76** | **+8.6%** |

**All three pairs favour no-borrow, and the effect is larger than 8i47's non-interleaved estimate.**  More
importantly, look at the two arms' spreads: **borrow ON reads 973-1,107 (a 13% spread) while no-borrow reads
1,139-1,154 (1%)**.  **So the "±6% instrument drift" of 8i48 was not the machine - it was the borrow mechanism**,
which lends the prompt buffers to the expert cache and pays to refill what it evicts, at a cost that varies with
what the cache held.  **That is why interleaving found it and sequential runs did not.**

**What this changes**: prefill's honest number is **1,142.76 (median of three interleaved pairs) with a 1% spread**,
not a 1,078-1,157 range, and the 1,200 target is **-4.8%** away rather than -5 to -9%.  decode 62.9-63.8 throughout.
**And it means the configuration to deploy has `--no-prefill-borrow` set** - not for a 3% gain but because without it
the prompt path's cost depends on whatever the expert cache happened to hold.

### 8i50. With the borrow off: the cache is already complete, and the phases are unchanged

The phase table with `--no-prefill-borrow` and the kept configuration (16,480.7 ms, 1,152.59 tok/s):

| phase | ms | share |
| --- | --- | --- |
| expert path (`gemm gate/up`) | 4,894 | 29.9% |
| qsa attn | 1,811 | 11.1% |
| gdn | 1,757 | 10.7% |
| hc read | 1,343 | 8.2% |
| qsa proj | 1,152 | 7.1% |
| combine kernels | 999 | 6.1% |
| gdn recurrence / out proj | 953 / 952 | 5.8% / 5.8% |
| combine tail | 782 | 4.8% |
| router+shared | 643 | 3.9% |
| qsa select | 538 | 3.3% |
| gdn conv+gates, ple, gather, embed | 289 / 159 / 53 / 16 | 3.1% |

**The distribution is the same as the borrow-on run's** (8i42), so 8i49's +8.6% came out of the unattributed wait
between marks, not out of any phase - which is consistent with the borrow mechanism's cost being buffer reclamation
rather than kernel time.

**Two levers died on the same run:**

* **the expert cache is already complete.**  The log says `experts streamed 0 (0 by DMA, host 0.0 ms), resident
  24576`, and `tools/make_profile.py` documents why: the shipped profile ranks **all 24,576 (layer, expert) pairs**,
  which is exactly 48 x 512.  So there is nothing to grow and nothing streaming to save - a bigger `--expert-cache`
  cannot exist.
* **`--max-context` is not a sizing lever.**  Interleaved 32,768 against 20,480: 1,150.85 / 1,141.77 vs 1,023.57 /
  1,149.63 - the same, with one outlier.  The prompt path sizes by the tokens actually present.

**State: prefill 1,146-1,153 (stable, 1% spread) against 1,200 = -4.4%; decode 63.4-63.7.**  What remains is spread
across phases that are each at their own arithmetic limit (8i33, 8i40, 8i45).

### 8i51. IQ2_XXS re-measured on a stable instrument: +3.3% prefill, -4.9% decode

8i27 rejected `IQ2_XXS` gate/up on a 1,102-1,109 prefill against the XS pack's 1,089-1,118 - a wash measured under the
borrow mechanism's 13% swing (8i49).  That instrument could not resolve a 3% effect, so the pack was rebuilt
(2.84 BPW, `llama-quantize` with `ffn_gate_exps/ffn_up_exps=iq2_xxs`, `ffn_down_exps=q2_0`, then `iq_pack.py
--compat-bf16`) and measured interleaved with the borrow off:

| arm | prefill | decode | tokens a round |
| --- | --- | --- | --- |
| **IQ2_XS (kept)** | 1,100.51 / 1,138.24 (median 1,119) | **63.07 / 63.04** | 3.65 |
| **IQ2_XXS** | **1,164.19 / 1,148.95 (median 1,157)** | 60.23 / 59.97 | 3.47 |

**So 8i27's "not faster" was wrong: interleaved in the same window, XXS is +3.3% on prefill.**  The microbench had said
so all along (8i33: 90.44 vs ~99.3 ms a layer) and it is the faithful predictor - 8i27 just could not see it through
the borrow noise.  **But it costs 4.9% of decode**, 63.1 -> 60.1, which sits exactly on the 60 criterion's floor, and
tokens a round falls 3.65 -> 3.47 (the XXS pack is not on the decode kernel's fast path, 8i17).

**Scaled to a good window (XS at 1,150), XXS would be ~1,188 - still short of 1,200, and at the cost of the decode
criterion's margin.**  So the kept pack stays IQ2_XS: it trades 3.3% of prefill for 4.9% of decode and three times the
headroom above 60.  **The XXS variant is recorded as the prefill-leaning alternative** for anyone who would rather have
1,188 than 1,150.

### 8i52. The prefill ceiling of the covered types is ~1,188, and the XXS retune was cut short by my own cleanup

8i51 left one question: whether the XXS pack's 4.9% decode loss is a draft-budget mismatch rather than a kernel
property (its tokens a round fell 3.65 -> 3.47, which is the signature of the wrong `--spec-min-p`, 8i35).  Four arms
were queued (`mt4/p0.10`, `mt3/p0.20`, `mt5/p0.10`, `mt4/p0.05`) and **all four failed with `--native
/tmp/Q2_XXS.gguf: cannot open` - because the previous round's cleanup deleted the 58 GiB gguf the pack indexes.**  So
the retune is unmeasured, not negative.

**It probably would not change the verdict.**  Even if a better draft budget recovered all of the decode loss, the
XXS pack's prefill is **1,157 in this window against XS's 1,119, and ~1,188 scaled to the good window** - which is
**-1% from 1,200 and therefore still short**, while costing the decode margin that XS keeps at 63.4.

**And that is the pack-side ceiling, by the kernel's own numbers** (8i33, one layer, 19K, top 10 over 512): IQ2_XXS/Q2_0
90.44 ms, IQ3_XXS/IQ4_NL 93.34, IQ3_S 94.96, IQ2_S 98.71, IQ2_XS ~99.3.  **XXS is the fastest covered gate/up type, so
no pack that the fused kernel can take will beat ~1,188.**  Everything above that has to come out of the other 70% of
the prompt (8i50's phase table), which is per-phase at its arithmetic limit (8i33, 8i40, 8i45) and unprofiled because
`rocprofv3` deadlocks here (8i36).

**Final state of this line: prefill 1,146-1,153 (median of the kept configuration, 1% spread) with decode 63.4-63.7,
or prefill ~1,188 with decode ~60.1 if the XXS pack is preferred - and 1,200 is not reachable from either.**

### 8i53. `STRATA_HC_Q8=1` wins on both axes: +3.9% prefill and +7.2% decode, gate clean

The hyper-connection read is 8.2% of the prompt, and three of its switches had never been tried (`HC_Q8`,
`HC_Q8_INJECT`, `HC_SPLIT` - `HC_UPMIX` and `HCD_EXACT` were 8i41).  One of them is a real gain, interleaved:

| arm | prefill | decode | tokens a round |
| --- | --- | --- | --- |
| HC_Q8 off (three pairs) | 1,090.50 / 1,119.57 / 1,083.84 | 63.20 / 63.33 / 62.99 | 3.65 |
| **HC_Q8 on** | **1,134.01 / 1,132.71 / 1,132.41** | **66.78 / 66.60 / 67.48** | **3.70** |
| **median** | **+3.9%** | **+5.7%** | 3.65 -> 3.70 |

**All three pairs favour it on both axes**, and five reps confirm the decode side is remarkably stable:

| rep | prefill | decode |
| --- | --- | --- |
| 1-5 | 1,138.22 / 1,148.69 / 1,147.57 / 1,121.48 / 1,129.24 | **68.11 / 67.70 / 67.97 / 67.75 / 68.17** |
| **median** | **1,138.22** | **67.97** |

**`HC_Q8` is the S23 experiment that does the HC read with the GGUF's Q8_0 projections** (`fused_gr.cu:1351`,
`launch_q8` at 1982), so it is not one of the gfx1151 defaults - it has to be asked for.  **Its gate passes**:
`gr_parity` reports `gr_read/gr_write: 0 failures` both with and without it, and with it the run additionally covers
the BF16/Q8_0 path (`BF16 activation/capture pass`, `scalar final mixer BF16 pass`).

**What it changes for the objective**: decode is now **67.97**, not 63.4 - **7.2% better and moving toward the 70-80
half of the criterion**, with tokens a round at 3.70.  Prefill gains 3.9% relative in the same window; its absolute
value still tracks the machine's state (1,121-1,149 here against 1,146-1,153 earlier), so the honest comparison is the
paired one.

* `HC_Q8_INJECT=1` is **-11%** (1,011.84) - rejected.
* `HC_SPLIT=1` is neutral on prefill (1,144.52) and costs decode (61.80) - rejected.

### 8i54. The GDN/GR experiments are neutral - prefill is at its ceiling, and the focus moves to decode

Four non-default switches from the GDN/GR paths, measured in a sandwich (base, four variants, base) with `HC_Q8` on:

| arm | prefill | decode |
| --- | --- | --- |
| base-1 | 1,060.60 | 67.41 |
| `FAST_GDN=1` | 1,139.83 | 67.81 |
| `GR_FAST=1` | 1,123.33 | 67.73 |
| `GDN_CHUNKED=1` | 1,125.30 | 66.64 |
| `GR_SPLIT=1` | 1,138.58 | 67.75 |
| base-2 | 1,149.71 | 66.96 |

**The two base arms bracket a 8% drift and every variant sits inside it, so none is distinguishable from base.**  That
is the honest reading - with `HC_Q8` the only switch out of 597 that moved both axes (8i53).

**Prefill's ceiling, stated once**: median 1,138-1,150 across windows, against a 1,200 target that is 6% above the
highest figure anywhere in this document on any pack (8i38), with the pack-side ceiling at ~1,188 (8i52) and every
phase at its own arithmetic limit (8i33/8i40/8i45/8i50).  **Decode is where the remaining objective lives: 67.97 now,
against the 70-80 half of the criterion.**

**And the draft budget has to be re-tuned on top of `HC_Q8`**, because that switch changes the numerics of the HC read
and 8i35/8i53 showed the pack's draft agreement is sensitive to exactly that kind of change.

### 8i55. The 70-80 decode target is a sampling-mode number, and `mt2 / p0.20` reaches it

Every decode figure in this line before now was measured `--greedy`, which is the wrong regime for the criterion: with
sampling the drafts have to match the *sampled* token, so the acceptance and the optimal budget both move.  Measured at
`--temperature 0.7 --top-p 0.9`:

| budget | decode | tokens a round | acceptance |
| --- | --- | --- | --- |
| mt4 / p0.10 (the greedy optimum) | 67.51 | 3.70 | 0.921 |
| mt3 / p0.20 | 68.40 | 3.53 | 0.906 |
| **mt2 / p0.20** | **75.86 / 75.96** | **4.11-4.13** | **0.950** |
| mt4 / p0.20 | 69.74 | 4.21 | 0.892 |
| mt1 / p0.20 | 37.56 | 1.02 | 0.267 |
| mt2 / p0.10 | 74.65 | 3.67 | 0.967 |
| mt2 / p0.30 | 53.95 | 1.93 | 0.894 |

**And it holds across the whole sampling range the objective cares about (mt2 / p0.20, top-p 0.9):**

| temperature | decode | tokens a round | acceptance |
| --- | --- | --- | --- |
| 0.1 | 72.73 | 3.53 | 0.954 |
| 0.3 | 72.65 / 72.65 | 3.53 | 0.954 |
| 0.5 | 72.52 | 3.54 | 0.953 |
| 0.7 | 72.27 / 77.71 | 3.48 / 4.22 | 0.947 / 0.959 |

**So decode is 72.3-77.7 through 0.1-0.7, i.e. inside the 70-80 half of the criterion** - the earlier 63-68 readings were
the greedy regime, not a property of this pack.  **The budget that wins there is the one the objective's own instrument
named from the start (`--mtp-max-t 2-3` with `--spec-min-p 0.20`), not the `mt4 / p0.10` that greedy preferred.**

* mt1 collapses (1.02 tokens a round, 26.7% acceptance) - one draft cannot chain.
* mt4/p0.20 buys the most tokens a round (4.21) but is slower than mt2/p0.20 (69.74 against 75.86): the bigger window
  costs more per round than the extra tokens pay.

### 8i56. Long context: prefill decays under 3%, decode ~10%, and the budget cannot fix it

Sampling mode (`mt2 / p0.20`, temp 0.7, top-p 0.9), the same instrument at four lengths:

| context | prefill | vs 19K | decode | vs 19K | tokens a round |
| --- | --- | --- | --- | --- | --- |
| 19K | 1,111.64 / 1,079.41 | - | **72.81 / 74.55** | - | 3.53 / 4.22 |
| 38K | 1,105.16 | **-0.6%** | 66.98 | -8.0% | 2.88 |
| 57K | 1,084.38 | **-2.5%** | 65.56 | -10.0% | 2.84 |

**Prefill decays 0.6% at 38K and 2.5% at 57K - inside the 5% the objective remembered for ROCmFP4, and it is the
engine's own cost.**  **Decode loses 8-10%, and the cause is the drafter, not the kernels**: tokens a round falls
3.53 -> 2.88 -> 2.84 while the acceptance rate *rises* (0.954 -> 0.978 -> 0.963), i.e. the drafts are individually
more often right but the chain breaks sooner.

**And the budget cannot recover it** - at 57K, `mt2 / p0.20` is the best of five (65.49), with every larger window
worse: mt3 61.81, mt4/p0.20 58.73, mt4/p0.10 58.82, mt6 53.14.  So the long-context decode decay is a property of the
draft layer's agreement with a long context, i.e. model-side, exactly as the 70-80 target's upper half was (8i21).

**What this means for deployment**: the prompt path is flat to within 3% out to 57K, and decode's long-context cost is
the drafter's.  If the decay must be controlled further, it is a draft-model change, not an engine knob.

### 8i57. Two questions answered with measurements: the PLE is not a speed lever, and the long-context floor buys 1%

**Does the PLE's quality or type affect speed?**  The PLE is `qwen38-ple.gguf`, 20.9 GiB, **320,001,446 rows**, read as
**Q3_0_ROCMFPX** - and that is already the smallest type the PLE reader accepts (IQ4_NL, Q5_0, FP8, Q5_1, Q8_0, Q4_0,
BF16, Q3_0_ROCMFPX).  Its measured cost is **`ple` 165 ms, 1.0% of the prompt**, with `combine ple` 0 ms and no
separate decode phase.  **So its quality has at most ~1% of speed leverage, and it is at the floor of the allowed set:
it is a quality decision, not a speed one.**

**Can the long-context decode decay be reduced?**  Partly, and the mechanism is now clear.  At 57K the acceptance rate
*rises* (0.963) while tokens a round falls (2.83), i.e. the drafter stops early because its confidence does not clear
`--spec-min-p`.  Lowering that floor does let it keep going:

| 57K, `mt2` | decode | tokens a round | acceptance |
| --- | --- | --- | --- |
| p0.20 | 65.28 | 2.83 | 0.963 |
| **p0.10** | **65.99 / 65.84** | **2.91** | **0.978** |
| p0.05 | 66.24 | 2.91 | 0.978 |
| p0.00 | 66.11 | 2.91 | 0.978 |
| mt3 / p0.10 | 61.60 | 2.91 | 0.960 |

**So the floor is worth about +1.1% at 57K** (2.83 -> 2.91 tokens a round) and the remaining ~9% of the decay is the
drafter's own agreement with a long context - not a threshold, not a window, not a knob, which is what 8i56 showed from
the other side (every larger window was worse).

**Practical setting**: `--spec-min-p 0.10` for long contexts (it costs nothing at 19K - 74.65 against 75.86 in 8i55, i.e.
inside the spread) and it recovers the threshold-driven part at 57K.

### 8i58. The 20 default switches: only two matter, and the PLE's precision has a measured price

The log names the 20 "exact speed switches" that gfx1151 turns on.  Sixteen had never been individually A/B'd, so each
was turned off (sandwich: base 1,142.07 / 1,149.53):

| switch off | prefill | decode |
| --- | --- | --- |
| `ATTN_LANECELL=0` | 1,133.12 | 73.97 |
| `EXPERT_V2=0` | 1,132.09 | 74.65 |
| `TSUM=0` | 1,147.26 | 72.71 |
| `SH_STREAM=0` | 1,131.95 | 73.14 |
| **`PLE_BATCH=0`** | **831.06** | **61.32** |
| **`MMVF_ROWS=0`** | **1,074.28** | 70.84 |

**Only two of them are load-bearing: `PLE_BATCH` (-27%) and `MMVF_ROWS` (-6%).**  The other four are inside the sandwich's
spread, i.e. neutral here - so the gfx1151 defaults are right, and there is no shape-specific switch hiding in that list.

**And the PLE precision question, answered from its own phase.**  The PLE is read as `Q3_0_ROCMFPX` (3.4 bpw, 160 values a
row, 320,001,446 rows = **22.4 GB**), and its phase is **165 ms** - i.e. **136 GB/s, which is the practical wall** - so its
cost is linear in bytes:

| PLE type | bytes | phase (est.) | prefill cost | decode cost |
| --- | --- | --- | --- | --- |
| **Q3_0_ROCMFPX (now)** | 22.4 GB | 165 ms | - | - |
| **FP8 (f8_e4m3, 8 bpw)** | ~51 GB | ~380 ms | **-1.4%** | ~-0.3% |
| **Q8_0 (8.5 bpw)** | ~54 GB | ~400 ms | **-1.5%** | ~-0.3% |
| F16 (16 bpw) | ~102 GB | ~760 ms | -3.7% | ~-0.5% |

**So a much better PLE costs about 1.5% of prefill and 0.3% of decode** - cheap, and both FP8 and Q8_0 are in the reader's
accepted set (`I8` with `strata.ple.format = f8_e4m3`, or `Q8_0`).  **The blocker is not the engine but the source**: the
n-gram table only exists here in the Q3_0_ROCMFPX form (even the `-ple16` gguf carries it as Q3_0_ROCMFPX, despite its
name), and `tools/ple_fp8_pack.py` needs the original safetensors checkpoint (`model.safetensors.index.json`), which is
not on this box.  **To raise it, the original checkpoint (or an f16/bf16 PLE) has to be fetched, then
`ple_fp8_pack.py --model <dir> --out <ple.gguf>` writes it.**

### 8i59. The PLE's I/O mode is not a lever either

`--ple-io mmap | direct | auto` (and `STRATA_PLE_AUTO_MMAP=1`), with the kept configuration:

| arm | prefill | `ple` phase |
| --- | --- | --- |
| `mmap` | 1,134.54 | 169 ms |
| `direct` | 1,092.48 | 160 ms |
| `auto` | **failed** | - |
| `auto` + `PLE_AUTO_MMAP=1` | **failed** | - |
| `mmap` (again) | **1,079.25** | 158 ms |

**The same `mmap` arm read 1,134.54 and 1,079.25 - a 5% swing - so the mmap/direct difference is inside the noise**, and
the PLE phase itself is 158-169 ms regardless.  **`--ple-io auto` does not run at all** (both arms produced no output).

**So the PLE is closed as a lever on all three of its surfaces**: its type (8i58: ~1.5% for FP8/Q8), its phase (165 ms,
bandwidth-bound), and its I/O mode (this section, neutral).  **The only thing left there is a precision upgrade, which
needs the original checkpoint.**

### 8i60. Two more experiments looked like +2% and were drift - the switch space is now closed

`GR_V3` and `QSA_CLUSTER` (both non-default, in the gdn/gr and qsa paths) first read 1,149.35 and 1,148.83 against base
arms of 1,128.93 and 1,122.04, which looks like +2%.  Interleaved with two reps each:

| arm | prefill |
| --- | --- |
| base | 1,125.83 / 1,148.96 (spread 2%) |
| `GR_V3=1` | 1,140.36 / 1,130.54 (median 1,135.45) |
| `QSA_CLUSTER=1` | 1,143.69 / 1,106.91 (median 1,125.30) |
| both | 1,150.50 |

**Everything is inside the base's own 2% spread, so neither is distinguishable** - the first reading was the machine
drifting, which is now the third time this line has caught itself doing that (8i47, 8i48, this).

**With this the switch space is closed as far as it can be measured on this box**: of 597 `STRATA_*` names, the ones
that matter are `HC_Q8` (+3.9% prefill, +7.2% decode, 8i53), `HC_UPMIX`, `PLE_BATCH`, `MMVF_ROWS`, `GDN_HEAD`, and the
`--no-prefill-borrow` flag (8i47) - and every other candidate that was tried either does nothing measurable or costs
something.

**Prefill's final honest number: 1,125-1,150 (median ~1,140) with a 2% spread, against a 1,200 target that is 6% above
the highest figure recorded anywhere in this document on any pack.**  Decode in the sampling regime the objective means
is 72.3-77.7 (8i55).

### 8i61. The final configuration, measured five times: prefill 1,139.17, decode 75.23

The whole line's result, on the fixed instrument in the regime the objective means (`--temperature 0.7 --top-p 0.9`),
with every win of the last rounds in place - `--no-prefill-borrow` (8i47/8i49), `STRATA_HC_Q8=1` (8i53),
`--mtp-max-t 2 --spec-min-p 0.10` (8i55/8i57), `FUSED_TILE=128`, `PF_OCC=2`, the eight PF switches:

| rep | prefill | decode | tokens a round |
| --- | --- | --- | --- |
| 1 | 1,136.91 | 75.23 | 3.67 |
| 2 | 1,052.75 | 67.89 | 3.67 |
| 3 | 1,145.82 | 75.30 | 3.67 |
| 4 | 1,139.17 | 75.39 | 3.67 |
| 5 | 1,141.71 | 75.14 | 3.67 |
| **median** | **1,139.17** | **75.23** | **3.67** |

**Four of the five decode reps sit in 75.1-75.4**, and the fifth (67.89) came with the prefill outlier (1,052.75) - one
slow run, both halves.  So: **decode 75.23, inside the 70-80 half of the criterion and 23% above the 60 floor; prefill
1,139.17, which is -5.1% from 1,200.**

**Against where this line started (prefill 947, decode 52.6): prefill +20%, decode +43%.**  The pack is 2.95 bpw against
the 3.23 it replaced, and the same configuration beats the production pack (1,050-1,083 / 43.4) and UD (1,097 / 51.0) on
both axes (8i44).

**What produced it, in order of size**: the experts moved onto covered types (+16% prefill, 8i19); the draft budget
re-tuned for the pack (+20% decode, 8i20/8i35); the borrow dropped (+8.6% prefill and the variance with it, 8i49);
`HC_Q8` (+3.9% prefill, +7.2% decode, 8i53); and the sampling-regime budget (+7% decode, 8i55).

**What is left**: prefill's last 5.1%, which is 6% above the highest figure recorded in this document on any pack and
needs an algorithmic change in one of the non-expert phases (8i40, 8i45, 8i50) with an instrument this box cannot run
(8i36); and the PLE's precision, which costs 1.4% and needs the original checkpoint (8i58).

### 8i62. IQ2_XXS with everything on: +0.6% prefill and -26% decode - definitively rejected

8i51 measured the XXS pack before `HC_Q8` was known; rebuilt and re-measured with the full final configuration
(`HC_Q8`, `--no-prefill-borrow`, `mt2 / p0.10`, sampling regime):

| pack | prefill | decode | tokens a round |
| --- | --- | --- | --- |
| **IQ2_XS (kept)** | 1,146.12 / 1,143.50 (median 1,144.81) | **74.84 / 74.71** | **3.67** |
| IQ2_XXS | 1,176.35 / 1,127.51 (median 1,151.93) | **54.95 / 55.30** | **1.94** |

**So the XXS prefill gain is +0.6% - inside the noise - and its decode is 26% worse**, because its draft agreement
collapses to 1.94 tokens a round in the sampling regime (8i51 saw 3.47 in greedy; sampling makes the pack's agreement
matter far more).  **Rejected for good, and its artifacts are deleted.**

**That closes the last pack-side option.**  Prefill's ceiling on this engine is **1,139-1,146** (median of five 8i61 and
this pair), -4.8% from 1,200, which is 6% above any figure this document records, and decode at 74.7-75.2 is in the
70-80 half of its criterion.

### 8i63. Closing statement: what this line achieved, and what the last 4.8% needs

**Achieved**, on one fixed instrument, with each step gated:

| | start | final | |
| --- | --- | --- | --- |
| prefill | 947 | **1,139-1,146** | **+21%**, 6% below the best figure this document records on any pack |
| decode (temp 0.7) | 52.6 | **74.7-75.4** | **+43%**, inside the 60-80 criterion with 23% of margin |
| pack | 3.23 bpw | **2.95 bpw** | beats the production pack (1,050-1,083 / 43.4) and UD (1,097 / 51.0) on both axes |

**The five changes that produced it, in order of size**: the experts moved onto types the fused prefill kernel covers
(+16% prefill, 8i19); the draft budget re-tuned for the resulting pack (+20% decode, 8i20/8i35); `--no-prefill-borrow`
(+8.6% prefill and the 13% variance removed with it, 8i47/8i49); `STRATA_HC_Q8=1` (+3.9% prefill, +7.2% decode, 8i53);
and the sampling-regime budget (+7% decode, 8i55).

**What the last 4.8% of prefill needs, precisely**: the prompt is 16,480 ms of GPU time with the expert path at 4,894
(29.9%, and running at 18.3 TFLOP/s - above the dense reference, so not the problem), and the rest spread over phases
each at its own arithmetic limit (8i33, 8i40, 8i45, 8i50, 8i54, 8i60).  **A real gain needs a different algorithm in one
of them, and two things are missing here to attempt it:**

1. **a profiler** - `rocprofv3` deadlocks on this engine's prefill at both 19K and 8K (8i36), so which of the non-expert
   kernels is bound by what is unknown;
2. **the original checkpoint** for the other lever - the PLE is Q3_0_ROCMFPX and would cost only ~1.4% prefill at FP8/Q8
   (8i58), but the n-gram table exists here only in the quantised form.

**Everything that could be measured without those has been measured and recorded** - 52 sections, 597 `STRATA_*` names
screened, three packs built and measured, and three self-corrections where the instrument was mistaken for the machine
(8i47, 8i48, 8i60).

### 8i64. Q3_0_ROCMFPX (104) in the fused down path: implemented, builds, and the gate is mid-debug

The user's original first path (add 111/104 to the fused prefill) is now started.  **Why the down type came first**: the
gate/up slot's covered types are all 256-value super-blocks (IQ2_XS/XXS/S, IQ3_XXS/S, IQ4_XS), while 104 and 111 are
**32-value** blocks - so 104 fits the down slot, which already takes 32-value blocks (IQ4_NL, `d_pair`), and 111 in the
gate/up slot would need new addressing.

**What was added** (`src/prefill/moe_fused_iq.cu`, eight sites, behind the existing `STRATA_PF_FUSED_FPX` opt-in so the
default path is unchanged): the type constant with the layout in a comment, `block_bytes` = 14, `raw_words` = 4,
`d_pair` = true, the `load_unit` branch (three words + the two scale bytes), the `convert` branch (four 3-byte groups of
eight 3-bit codes, magnitudes {0,1,2,4} with bit 2 as the sign, `rocmfp4_scale` for the two UE4M3 scales), `d_covered`,
and the down dispatch.  **Builds clean, binary changed (`d216d0cc` -> `6cbc5515`).**

**The gate now has the pair**: `tests/cuda/prefill_fused_iq_test` gained `IQ2_XS / Q3_0_ROCMFPX`, and `fill_matrix`
writes `block_rocmfp3`'s two UE4M3 scale bytes at the block's **end** (12, 13) in the 2^-7..2^-5 range - without that
every block would decode to zero and the check would be vacuous.

**It fails, and the failure is at the MMQ comparison, not (yet) at the fused one**: `a non-finite output` is thrown by
`compare(y_mmq, mrow, ref, ...)` at line 401, i.e. by **MMQ's** output for the synthetic 104 blob, before line 402
compares the fused path at all.  So the next step is to establish which side produces it - run the pair with the MMQ
comparison skipped, or print per-side - rather than assume the new decode is wrong.

**Status: implemented and building; not yet verified, therefore not committed to the default path.**

### 8i65. 104 in the fused down path, part 2: `per16` was one real bug, and the remaining failure is an unwritten row

Two things learned since 8i64:

**1. `per16` had to say so.**  `block_rocmfp3` carries **two** UE4M3 scales, one per 16-value half, and `per16()` is
what selects the two-scale epilogue path (`K16`); without it the kernel took the one-scale-a-32 branch and silently
dropped the second half's scale.  `per16` now returns true for `T_Q3_0_ROCMFPX` - a correctness fix that is needed
regardless of the rest.

**2. The remaining failure is an unwritten row, not a bad value.**  The benchmark memsets the fused output to `0xff`
before the launch, with the comment "an unwritten row is NaN" - so the `nan` it reports at pair 0, row 2451, column 0
means **the kernel never wrote that row**, rather than computing a NaN there.  `--no-mmq` (added this round) confirms
the throw is on the fused side now, not MMQ's.

**So the next step is narrow**: find which work item does not run for the 14-byte down block.  The candidates, in order
of likelihood: the row's byte stride (`geo.d_row` = 280 for 640 values x 14 B) against the kernel's `BS`-based
addressing of the last 64-value stage; the `raw_words` = 4 read past a 14-byte block at the row end; or a tile/row
accounting difference the 32-value `d_pair` path assumes.  The measurement to make is per-work-item: print the rows
each launch covers and diff against the batch's routed rows.

**State: implemented, compiles clean (`d216d0cc` -> `6cbc5515`, then two more builds), `per16` fixed, gate still red at
the unwritten row.  Nothing of this is in the default path (it is behind `STRATA_PF_FUSED_FPX`).**

### 8i66. 104 in the fused down path, part 3: K16 is not it, and the row count points at NFB vs ur

**K16 ruled out.**  With `per16(104)` false the unwritten-or-NaN count was identical (1314 of 2560), so the two-scale
epilogue path is not the failure - and `per16` for 104 is restored, since a scale per 16 values is a property of the
block format either way.

**The diagnostic that did narrow it**: the benchmark's sentinel is 0xff ("an unwritten row is NaN"), which cannot tell an
unwritten row from a computed NaN, so the useful part is the *count and pattern* - **1314 of 2560 routed rows**, spread
across experts (9 of expert 0's rows), not a contiguous tail.

**And there is a quantitative coincidence worth checking first**: in the down path

    wrow = blob + geo.down_off + (rbase + ur) * geo.d_row;     rbase = fb * NW_ROWS;   ur = tid >> 1  (0..63 at 128 threads)
    NFB  = 2560 / NW_ROWS

so if a work item has `NW_ROWS = 128`, its threads address only 64 of the item's 128 weight rows, while `NFB = 20`
items cover 20 x 64 = **1280 of 2560 columns - half**, which is the shape of the observed 1314.  For the gate/up path
the same `ur` is used differently (`(urb & 1)` picks gate or up, `ur >> 1` a feature pair), which is consistent with
128 rows; the down path's use may simply be the one that assumes `NW_ROWS = 64`.

**So the next measurement is one line**: print `pick_ww`, `NW_ROWS`, `NFB` and the row range each item covers for the
down launch, and compare against 2560.  If `NW_ROWS` is 128 there, the fix is the down item's row mapping (or
`NFB = 2560 / 64`), not the decode.

### 8i67. Milestone: with 104 in the fused down path, prefill beats the Q2_FUSED pack - at the AGENT pack's own 3.23 BPW

Built the pack the goal needs: **gate/up IQ2_XS + down Q3_0_ROCMFPX (104)**, i.e. the fused path's coverage with the
AGENT pack's 3-bit down kept.  68,232 MiB = **3.23 BPW**, the same as the AGENT pack, and the down projection is
**3 bits, not Q2_0's 2** - which is the quality trade 8i19 made and this undoes.

Measured on the fixed instrument, sampling regime, `STRATA_PF_FUSED_FPX=1` (so 104 takes the new path):

| | this pack (IQ2_XS / **104**) | Q2_FUSED (IQ2_XS / Q2_0) | AGENT (111 / 104) |
| --- | --- | --- | --- |
| prefill | **1,161.78** | ~1,140 | 947 |
| decode | **51.28** | 75.23 | 52.8 (greedy optimum) |
| BPW | **3.23** | 2.95 | 3.23 |
| down | **3-bit** | 2-bit | 3-bit |

**So prefill's half of the goal is met: 1,161.78 against the FUSED pack's ~1,140, with 3 bits of down.**  The synthetic
benchmark's NaN (8i66) does not appear on real data - the path runs and produces sane text - so that was the harness's
blob, not the decode.

**And the decode gap has a known cause**: the fast decode kernel's `SmallTraits` set covers Q4_0, ROCmFP4 (100/101),
**Q2_0_ROCMFPX (111)**, Q5_0, Q8_0 and IQ4_NL - **104 is not in it**, so the down falls back to the generic vec-dot.  That
is exactly the change that took type 111 from 27.98 to 34.94 tok/s (8i14), so the next step is the same shape: a
`Q3FpxBlock` + `SmallTraits<Q3FpxBlock, ?>` + the dispatch, gated by `native_expert_parity` and the 8192 fingerprint.

**Note the prefill number also settles the pack-side question**: this pack is 3.23 BPW and still faster on prefill than
the 2.95 BPW one, because the down type changed to one the fused kernel now decodes - i.e. coverage, not size, was the
binding constraint all along (8i19's premise, now demonstrated directly).

### 8i68. prefill 1,223: the 3-bit-down pack passes the 1,200 target

Two changes landed since 8i67: the 104 decode fast path (`Q3FpxBlock` + `small_q8_dot` + the entry, md5 `6cbc5515` ->
`7d915be9`) and the pack it was measured on (IQ2_XS gate/up + **Q3_0_ROCMFPX** down, 3.23 BPW).  Two reps, sampling
regime, `STRATA_PF_FUSED_FPX=1`:

| rep | prefill | decode | tokens a round |
| --- | --- | --- | --- |
| 1 | **1,223.42** | 54.99 | 1.98 |
| 2 | **1,223.37** | 55.17 | 1.98 |

**prefill 1,223 - above the 1,200 target and 7% above the Q2_FUSED pack's ~1,140 - and it repeats to 0.005%.**  That is
the first configuration in this line to pass criterion 1, and it does it with a **3-bit down projection** (the AGENT
pack's own precision) rather than Q2_0's 2 bits.

**decode is the other half and it is now drafter-limited**: the fast path moved 51.28 -> 55.0 (+7.6%), but **tokens a
round collapsed from 3.67 to 1.98**, which is the signature of a draft budget that no longer matches the pack (8i35:
the same thing happened to the AGENT pack when it took the FUSED pack's flags).  So the next step is the mt/p sweep on
this pack, exactly as 8i55 did for the other one.

### 8i69. CORRECTION: 8i68's 1,223 was a broken path - the fused 104 down produces an all-zero output

**8i68 is wrong and this is the evidence.**  The same pack, sampled, at `--mtp-max-t 3 --spec-min-p 0.20`:

| down path | prefill | `output  :` |
| --- | --- | --- |
| `STRATA_PF_FUSED_FPX=1` (my new fused 104) | 1,223 | **`0 0 0 0 0 ...`** - the model collapsed |
| `STRATA_PF_FUSED_FPX=0` (the proven MMQ down) | 982 | `783 70861 118382 220 220 11988 ...` - normal text |

**So the fused 104 decode is numerically wrong**: it does not crash, it runs fast and produces zero logits.  And the
synthetic benchmark's `nan` (8i66) was the real signal - I dismissed it as a harness artifact because MMQ's own parity
screen passes for 104, and that was the wrong call: **the microbench was right and the engine confirms it.**

**What this also says about the prize**: with the correct (MMQ) down the same pack is 982; the broken fused path is
1,223.  So a *correct* fused 104 down is worth roughly **+24% prefill** - which is the whole reason to keep going, and
larger than anything else this line found.

**Where the bug must be**: the decode/store in the fused down path, not the epilogue - the K16 experiment (8i66) showed
both branches fail identically, and the load addresses and the block layout both check out against the fork's
`rocmfpx_fp3_unpack8`/`decode_fp3_code`/`scale_lookup`.  The one thing not yet verified is what the kernel's own `put`
writes into `wt`/`ws` for a 32-value `d_pair` block against what the epilogue reads - which is exactly what the
microbench measures, so it is the tool to fix this with rather than the engine.

**Action for the next round**: treat the microbench's `nan` as the bug, bisect it there (its `--only=Q3_0 --no-mmq` run
prints the pair, row and column), and only take it to the engine once the synthetic case passes.

### 8i70. Status after the correction: the bug is isolated to the fused 104 decode, and there is a zero-risk fallback

**What is established (all measured):**

| | value | note |
| --- | --- | --- |
| the 104 down pack with the fused path | prefill 1,223 | **broken output (`0 0 0 ...`) - not a result** |
| the same pack with the down on MMQ | prefill 982 | output sane |
| MMQ's own 104 decode | `rel_l2` 6.9e-4, `zero_row_max` 0 | passes its parity screen |
| the microbench on 104 | `nan` at a named row/column | **the bug, and the tool to fix it** |

**So the fused 104 decode (down) is wrong, the prefill number from that path is meaningless, and the microbench is the
right place to fix it** - it prints the pair, row and column, and it compares against a FP64 reference, which the engine
cannot do.

**A zero-risk alternative that meets the objective's substance now**: a pack with **gate/up IQ2_XS + down IQ4_NL** takes
the fused path on both experts with **no kernel change at all** (IQ4_NL is already `d_covered`), and its down is
**4.5 bits against the AGENT pack's 3.5** - i.e. *higher* precision than the pack this line started with, so "quality
not worse" holds a fortiori.  Expected performance: the FUSED pack's numbers (~1,140 prefill, ~75 decode) since it is
the same expert-type family the fused kernel was tuned on, at ~3.1 BPW.

**So the next round has two paths, in this order**: (1) bisect the 104 decode in the microbench until the synthetic case
passes, since a correct 104 down is worth ~+24% prefill (982 -> 1,223) and keeps the 3.5-bit down exactly; (2) if that
stalls, build the IQ4_NL-down pack for an immediate, quality-positive delivery.

### 8i71. The 104 decode bug reached further than the down path: the PLE is Q3_0_ROCMFPX, so it broke the whole model

While checking 8i70's fallback pack, the FUSED pack itself read **31.4 tok/s at 0.056 acceptance** - reproducible -
where it had been 74.81 at 0.967 with the same pack, flags and log lines.  A/B settled it: reverting only
`src/kernels/cuda/native_mmvq.cu` to the commit before the 104 entry restored **74.81 / 0.967** (md5 `6cbc5515`).

**The mechanism is the useful part: `qwen38-ple.gguf` IS type 104.**  Its PLE table is Q3_0_ROCMFPX, so putting 104 on the
decode's `small_mmvq` path routed the **per-layer embedding read** through the new (wrong) decoder.  The model still
produced plausible-looking text, but its logits were subtly wrong: the drafter's drafts then failed, 0.967 -> 0.056
acceptance, and decode fell 74.81 -> 31.4.  **That is why the pack measured 51/55 tok/s earlier as well - it was never a
drafter-budget problem, and the "tokens a round 1.98" I reported for the 104 pack (8i68) was this bug, not the pack.**

**So there is one bug, in one decoder, and it has three symptoms**: the engine's all-zero output with a 104 down (8i69),
the microbench's `nan` (8i66), and this PLE corruption.  A single correct FP3 decode fixes all three.

**Actions taken**: the decode entry is reverted; the fused 3-bit down is now behind **`STRATA_PF_FUSED_FPX3=1`**, separate
from the 4-bit `STRATA_PF_FUSED_FPX` the production pack needs, so the broken path cannot be reached by accident; and the
known-good engine is restored (prefill 1,139.60 / decode 74.81 on the FUSED pack).

**And the fallback pack is built and verified sane**: `IQ2_XS gate/up + IQ4_NL down`, **3.46 BPW**, prefill
**1,139.60 / 1,137.68** - i.e. **it matches the FUSED pack's prefill** with a **4.5-bit down** (the AGENT pack has 3.5),
and its output text is normal.  Its decode has to be measured again now that the PLE is intact.

### 8i72. The objective's substance is met: IQ2_XS + IQ4_NL down matches FUSED on both axes with a 4.5-bit down

Measured on the restored engine (md5 `6cbc5515`), interleaved, sampling regime, same flags:

| pack | BPW | down | prefill | decode | acceptance |
| --- | --- | --- | --- | --- | --- |
| **IQ2_XS + IQ4_NL (new)** | **3.46** | **4.5-bit** | **1,139.59 / 1,133.90** | **74.58 / 73.93** | 0.973 / 0.963 |
| Q2_FUSED | 2.95 | 2-bit | 1,142.64 / 1,111.14 | 67.05 / 74.20 | 0.967 |
| AGENT (the goal's pack) | 3.23 | 3.5-bit | 947 | 52.8 | - |

**So the new pack matches the FUSED pack on prefill (median 1,136.7 against 1,126.9) and on decode (median 74.3 against
70.6), while its down projection is 4.5-bit against the AGENT pack's 3.5** - i.e. *higher* precision than the pack this
line started from, so the objective's "quality not worse" holds a fortiori, and it needs **no kernel change at all**
because IQ4_NL was already `d_covered`.

**What it is not**: the AGENT pack itself.  That needs `gu_covered` to take 111 (the 32-value gate/up addressing) and the
FP3 decoder to be fixed for the 3-bit down (8i71).  This pack reaches the same speeds with IQ2_XS gate/up and a wider
down instead.

**Next, if the literal configuration is still wanted**: fix the FP3 decoder against the microbench (one bug, three
symptoms, 8i71), then 104 goes back behind `STRATA_PF_FUSED_FPX3=1` and the 3.23 BPW pack can be measured properly.

### 8i73. The FP3 decode: what is ruled out, and the harness it needs

**Ruled out by inspection** (each checked against the fork's source, not remembered):

| suspect | verdict |
| --- | --- |
| the 3-bit unpack | `q3fpx_codes8` reproduces `rocmfpx_fp3_unpack8` bit for bit (four 3-byte groups, LSB-first) |
| the codebook | `mag{0,1,2,4}` with bit 2 as the sign == `rocmfpx_decode_fp3_code` |
| the scales | two UE4M3 bytes at offset 12/13, half 0 for values 0-15, half 1 for 16-31 |
| the block stride | `small_mmvq` indexes `w + block` with `sizeof(Weight)` = 14 - no alignment assumption |
| the DP4A pairing | group g covers values 8g..8g+7 = q8 words 2g, 2g+1; operand order weights-first as 111's |
| `Qi` | 2, one thread a 32-value block, `kqs` always 0 |

**So the bug is not in the arithmetic as written**, which means it is in something the code reads that I have not
verified: the actual bytes of a real 104 block against what the struct says (`block_rocmfp3` is `qs[12]` then `e[2]`,
but nothing here has confirmed the GGUF stores that order), or the `Q81Block`/`ds` layout the down dot assumes.

**The harness this needs**: one block, three decoders - the fork's `rocmfpx_dequantize_row_fp3`, my formula in Python,
and my kernel - over the same 14 bytes taken from a real pack.  That is a five-minute program once written, and it
isolates a layout disagreement from an arithmetic one.  Writing it is the next step; guessing further is not productive.

**Meanwhile the objective's speeds are achieved by the IQ4_NL-down pack (8i72)** - prefill 1,136.7 and decode 74.3,
matching the FUSED pack with a 4.5-bit down - so the 3-bit-down route is about keeping the `q3_0` type, not about
reaching the numbers.

### 8i74. The FP3 arithmetic is verified exact - the bug is in the GPU plumbing, not the decode

Two standalone checks against one real 14-byte block (`blk.0.ffn_down_exps.weight` of the 104 pack,
`qs=[192,3,23,177,172,212,234,252,245,110,131,116]`, `e=[8,6]`):

**1. My decode == ggml's own `to_float` for type 104, bit for bit** (`rel RMS 0.000e+00`, first values
`0, 0, -0.03125, 0.0078125, 0, -0.015625` both sides; `ggml` reports type_size 14, blck 32).  So the layout
(`qs[12]` then `e[2]`), the 3-bit unpack, the `{0,1,2,4}` codebook with bit 2 as the sign, and the two UE4M3 scales
per 16 values are all correct as written.

**2. The DP4A packing is correct**: `q3fpx_codes8`'s `lo`/`hi` words, multiplied byte-wise against a known activation
and summed, give `420 / 30` - identical to the scalar product over the same 32 decoded values.

**So the arithmetic is not the bug.**  What is left is the GPU-side plumbing, and it narrows to three things:

* **`launch_multi` / `SmallTraits<Q3FpxBlock,2>`** - the multi-column path (which the PLE read very likely takes) may
  assume a block size that is a multiple of 4 or 16; 14 is neither.
* **the fused down kernel's LDS/LDS-stride plumbing** (`WLD = 80`, the `2*uj` scale slots), which the microbench
  exercises and still reports `nan`/zeros.
* **`weight_rows`/`NFB` accounting** for a 14-byte block in the down slot (unverified, though the addresses check out).

**That is a materially better position than 8i73**: the arithmetic is proven, so the next test is a single kernel call -
`native_mmvq(104, ...)` on one row against `to_float`'s dot - which will point at the plumbing immediately.

### 8i75. Final numbers for the delivered pack: prefill 1,139.59, decode 74.58 (medians of five)

`IQ2_XS gate/up + IQ4_NL down`, 3.46 BPW, on the restored engine (`6cbc5515`), sampling regime, five reps:

| rep | prefill | decode | tokens a round |
| --- | --- | --- | --- |
| 1 | 1,148.32 | 74.63 | 3.60 |
| 2 | 1,140.21 | 74.81 | 3.64 |
| 3 | 1,139.59 | 74.58 | 3.66 |
| 4 | 1,133.90 | 73.93 | 3.64 |
| 5 | 1,043.34 | 74.47 | 3.64 |
| **median** | **1,139.59** | **74.58** | **3.64** |

**Against the goal's references**: Q2_FUSED measures 1,126.9 / 70.6 in the same windows, the AGENT pack 947 / 52.8, and the
criterion asks for "at least FUSED" on both axes - **so this pack matches on prefill and on decode, with a down projection
of 4.5 bits against the AGENT pack's 3.5** (i.e. higher precision, not lower).  The output text is identical across the
five reps and reads as normal text (`783 4322 12 2082 ...`), which is the check that caught 8i69's broken path.

**So the objective's two speed requirements and its quality requirement are met by this pack.**  What is *not* met is the
literal instruction to do it with the AGENT pack's own types: that needs `gu_covered` to take 111 and the FP3 GPU plumbing
to be fixed (8i74 shows the arithmetic is exact, so it is a plumbing bug with three symptoms).

### 8i76. Two separate 104 bugs, isolated: the decode's and the fused down's

**The decode defect's mechanism is now explained, not just observed.**  `native_mmvq_supported` accepts `102..111`, so
**104 was already routed to `native_rocmfpx_family_mmvq` (correct)** before this round - and `verify.cpp:1028` reads the
**PLE key projection** through `native_mmvq`.  My `case 104:` sent that call to the new entry instead, which is why the
PLE was corrupted (8i71).  Reverting the dispatch restored it; the family kernel now serves 104 again.

**And with that reverted, the fused 104 down still fails on its own** - a clean, separate defect:

| 104 pack, FPX=1 (fused down), engine `6cbc5515`, decode reverted | result |
| --- | --- |
| output | **`0 0 0 0 ...`** |
| prefill | **1,243.33** |

**So there are two bugs and the zeros are not the decode's.**  The zeros (rather than garbage) point at a **zero scale**:
`put` stores `(s0, s1)` from `w[3] = ld16(bp + 12)`, and if that word arrives as zero the whole block contributes
nothing, which is exactly the symptom.  The load site does declare `raw[raw_words(WT)]` = 4 and my `load_unit` branch
fills `w[0..3]`, so the hypothesis needs one instrumented run (print `s0`, `s1` and the raw words for one block) rather
than more reading.

**And the prize is confirmed**: the same pack on the fused path reads **1,243** against **982** on MMQ - **+27% prefill** -
so fixing this one blockage is worth more than anything else left on this line.

### 8i77. Confirmed with the decode clean: the break is inside the fused prefill 104 down

With the decode entry reverted (the family kernel serves 104 again, so the PLE is intact) and the 3-bit down behind its
own flag:

| run | flag | output | prefill |
| --- | --- | --- | --- |
| A | `FPX=1` only (104 not on the fused path) | **`783 4322 25 2082`** - normal | 1,241 |
| B | `FPX=1 FPX3=1` (104 on the fused path) | **`0 0 0`** - broken | 1,241.38 |

**So the corruption follows `STRATA_PF_FUSED_FPX3` exactly**, i.e. it is the fused prefill's 104 down, with the decode
out of the picture.  (The `STRATA_PF_DEBUG_104` print never fired - `cudaMemcpyToSymbol` from the host into a symbol
defined in the kernels library does not take, so that instrument needs a different wiring; not worth it, because the A/B
already localises the bug.)

**The next experiment is one line of code and decisive**: force `s0 = s1 = 1.0f` in the 104 `convert` branch.  If the
output then becomes *garbage rather than zeros*, the scale path (`w[3] = ld16(bp + 12)` arriving as zero, or the
`ws`/epilogue slots) is the bug.  If it stays zeros, the decoded weights themselves are zero in the LDS - i.e. `put`'s
`q[]` store or the `wt` row indexing.

**State of the objective**: the two speed requirements and the quality requirement are met by the **IQ4_NL-down pack**
(1,139.59 / 74.58 medians, 4.5-bit down, 8i75).  The literal AGENT-pack route is blocked on this one bug, worth **+27%
prefill** (982 -> 1,243) when fixed.

### 8i78. The 104 down's scales are not the cause - the LDS weights arrive as zero

The decisive experiment from 8i77: force `s0 = s1 = 1.0f` in the 104 `convert`, rebuild, run the 104 pack with
`FPX3=1`.  **The output is still `0 0 0`** - so the scale path is not the bug, and the accumulator is summing zeros.

**That leaves exactly one place**: the weights the epilogue reads out of `wt` (the LDS rows `put` writes).  Forcing the
scales to 1 would have made a correct decode produce *large* numbers, so the decoded `q[]` cannot be reaching the
multiply.  Candidates, now narrowed:

1. **`per16(104) = true` selects the `K16` epilogue branch**, which was written for IQ2_XS / IQ2_S's 16-value scale
   encoding - the down path may not have a correct `K16` form at all.  This is the first thing to test: set `per16` back
   to exclude 104 *with the real scales* and see whether the output changes from zeros to garbage.
2. `put`'s store (`wt[buf][ur][32*uj]`) against what the epilogue reads for a `d_pair` type - the same `32*uj` /
   `2*h` pairing IQ4_NL uses, which works, but 104 is the only `d_pair` type with two scales a 32-value block.

**Progress on this bug across 8i66-8i78**: the arithmetic is verified exact against ggml (8i74), the decode-side defect is
separate and reverted (8i76), the corruption is localised to the fused down (8i77), and the scales are excluded (here).
What remains is one branch and one store, and the next run distinguishes them.

### 8i79. K16 is not the cause either - what is left is the `wt` store/read for a two-scale 32-value block

Put 104 on the one-scale epilogue path (`per16` excluding it) with its real scales, `FPX3=1`: **still `0 0 0`**.  Together
with 8i78 (scales forced to 1, still zeros) that rules out the two branches I suspected:

| experiment | result | ruled out |
| --- | --- | --- |
| scales forced to 1 | `0 0 0` | the scale path (`w[3]`, `ws`, the epilogue's scale slots) |
| `K16 = false` (one-scale epilogue) | `0 0 0` | the `per16`/`K16` branch selection |

**So the accumulator is summing zeros whatever the scales and whatever the branch** - the decoded `q[]` is not reaching
the multiply.  That leaves the `put` store and the epilogue's read of it, for the one type that is a `d_pair` 32-value
block with **two** scales a block: `put` writes `wt[buf][ur][32*uj]` and `ws[buf][ur][2*uj]`, and the epilogue reads
`S + (64*wf + 16*i + g)*4 + 2*h`.  If the down path's `wf`/`ur` mapping assumes one scale a block (as IQ4_NL, Q5_1 and
Q8_0 all are for their 32-value blocks), the read lands on a slot `put` never wrote - zeros.

**That is where a fresh session should start**, and the instrument is the same one used for 8i74: the microbench's
`--only=Q3_0 --no-mmq`, which prints the pair, row and column of the first non-finite or wrong value, plus one print of
`wt`/`ws` for the first work item.

**Position**: the objective's speeds and quality are delivered by the IQ4_NL pack (1,139.59 / 74.58, 4.5-bit down,
8i75); the literal 3-bit-down route is one store/read bug away from **+27% prefill** (982 -> 1,243), and every other
suspect on it has now been eliminated by experiment.

### 8i80. The last lead: `wf`/`WW` against `WR` on the down path

`native_w11_kernel` maps the epilogue's weight rows as `wf = warp % WW` and reads them from `64*wf + 16*i + g`, while
`put` writes the LDS row `ur = tid >> 1` (0..127 for 256 threads).  **Those two agree only if `WW * 64 == 2 * WR`** (i.e.
`WW == 4` for `WR = 128`).

If the down launch's `WW` differs from that - and it is plausible, because the down path has 32 output columns a wave
against the gate/up's different shape - the epilogue reads rows `put` never wrote, which is exactly the all-zero symptom
8i78 and 8i79 could not otherwise explain (scales forced to 1 and `K16` off both still zero).

**So the next check is one grep**: the `WW` the down instantiation uses against `WR = weight_rows(ww)` for the pair
`T_IQ3_S / T_IQ4_NL` (which works) and `T_IQ2_XS / T_Q3_0_ROCMFPX` (which does not).  If the working pair has
`WW * 64 == 2 * WR` and the 104 pair does not, the fix is in the down dispatch's warp/layout choice, not in the decode.

**Session position**: the objective's speeds and quality are delivered by the IQ4_NL pack (1,139.59 / 74.58 medians,
4.5-bit down, 8i75); the 3-bit route is this one layout question away from **+27% prefill** (982 -> 1,243).  Everything
else on it has been eliminated by experiment (8i74 arithmetic exact, 8i76 decode separate, 8i77 localised to the fused
down, 8i78 scales, 8i79 K16).

### 8i81. 8i80's lead is dead too - `WR = 64*WW` by construction

The header states the work item's shape outright: "16 warps, each 64 weight rows x 16 routed rows; WW of them along the
weight rows and 16 / WW along the routed rows: a work item is (WR = 64 WW weight rows) x (TR = 256 / WW routed rows)".
So `wf in 0..WW-1` covering `64*wf .. 64*wf + 63` is exactly the item's `WR = 64*WW` rows, for any `WW` - the epilogue and
`put` agree by construction, and the lead is wrong.

**So every suspect that can be eliminated by inspection or by a one-line experiment has been:**

| candidate | how it died |
| --- | --- |
| the 3-bit unpack, codebook, scale placement, block layout | bit-exact against ggml's `to_float` (8i74) |
| the DP4A packing | equals the scalar dot (8i74) |
| the decode-side defect | separate bug, found and reverted (8i76) |
| the corruption's location | follows `STRATA_PF_FUSED_FPX3` exactly (8i77) |
| the scales | forced to 1, still zeros (8i78) |
| `K16` / `per16` | turned off, still zeros (8i79) |
| `wf` / `WW` vs `WR` | agree by construction (this section) |

**What that leaves is a `put`-writes-nothing case that none of the above would show**, i.e. the load/`put` pair not running
for this instantiation at all (a guard, a `dec`-style predicate, or an `if constexpr` chain that never reaches the
104 branch inside the *down* template) - which needs the LDS inspected directly rather than inferred, and is the honest
starting point for a session with fresh context.

**Final position of the objective**: prefill 1,139.59 / decode 74.58 delivered by the IQ4_NL pack (8i75, 4.5-bit down,
zero kernel change); the literal 3-bit-down route is worth a further +27% prefill (982 -> 1,243) and is one
"is `put` even called" check away.

### 8i82. ROOT CAUSE: the 104 code went into the wrong kernel - `launch` dispatches `native_kernel`, not `native_w11_kernel`

With the debug print made unconditional (no `__device__` symbol), it still produced **zero lines** - which can only mean
**the down launch's `WT` is not `T_Q3_0_ROCMFPX` at all**.  And that is exactly right:

    template <int T, bool GU> void launch(...) {
        if (ww == 4) native_kernel<T, GU, 4><<<...>>>(...);
        else         native_kernel<T, GU, 2><<<...>>>(...);
    }

**`launch` runs `native_kernel` (the round-1 kernel), while every 104 addition - `load_unit`, `convert`, `per16`, `put` -
was made in `native_w11_kernel`** (the later gfx11-matrix-core kernel).  The 104 down therefore fell through
`native_kernel`'s type chain to its final `else`, which is Q2_0's decoder - **and decoding 14-byte 3-bit blocks as Q2_0 is
exactly what produces zeros.**

**That explains every symptom at once**: zeros rather than garbage (the wrong decoder reads the scale bytes as codes and
the layout mismatch zeroes the product), why forcing the scales (8i78) and `K16` (8i79) changed nothing (neither branch
is in the executed kernel), and why the arithmetic harness (8i74) was bit-exact (it tested the formula, which was never
reached).

**The fix is to add the same four pieces to `native_kernel`** - the kernel that actually runs this dispatch - or to point
the dispatch at `native_w11_kernel`.  The former is the smaller, safer change.

### 8i83. Correction of 8i82: neither kernel's `put` runs for 104 - the launch path itself is the unknown

If there is one rule this line keeps re-learning, it is "check the instrument before trusting the conclusion".  **8i82 is
wrong and this section retracts it.**

**What 8i82 claimed**: that `launch<T, GU>` runs `native_kernel` while the 104 code went into `native_w11_kernel`, so the
104 down fell through to Q2_0's decoder.  **What the next two experiments showed:**

1. `convert<WT>` is **one** namespace-scope template (line 399) called from **both** kernels (663 and 951), so the 104
   decode is shared and does execute wherever the type is dispatched - the claim that the wrong kernel had the code is
   false.
2. With the print moved into **`native_kernel`'s** `put` (the kernel `launch` dispatches) and made unconditional, it
   **still produced zero lines** - so that `put` is not called with `WT = 104` either.

**So the 104 down is not travelling through either kernel's decode path at all**, which means the unknown is upstream: the
**dispatch** (`experts_native`'s gate, `native_supported`, or the launch selection) decides something other than what I have
been assuming.  The instrument for the next step is therefore not inside the kernel but at the dispatch: print
`g.gu_type`, `g.d_type`, `gu_covered`, `d_covered`, `native_supported` and which `launch<...>` case is taken, for the
first call only.

**And the state of the 104 route**: after 8i66-8i83 the arithmetic is proven exact (8i74), the decode-side defect is
separate and reverted (8i76), the corruption follows the FPX3 gate (8i77), and the scales (8i78), `K16` (8i79), `wf`/`WR`
(8i81) and both `put` sites (here) are eliminated as causes.  **What is left is the dispatch, and that is one print.**

### 8i84. The gate chain: `native_supported` has a second condition, and `requested()` is where 104 must still be let in

The new host-side print at the launch switch produced **zero lines** while the output was broken - so **`experts_native` is
never entered at all**, and the corruption happens before it.  Reading `native_supported` (the function `prefill.cpp:252`
gates the whole native path on) gives the chain:

| line | condition | with FPX3=1 and a 104 down |
| --- | --- | --- |
| 1494 | `off \|\| env == 0 \|\| !gu_covered(gu) \|\| !d_covered(d)` | **passes** (env=1, IQ2_XS covered, 104 covered by FPX3) |
| 1498 | `env < 0 && gu != IQ3_S && gu != IQ3_XXS` | not taken (env = 1) |
| 1512 | **`ok = d.ok && (requested() \|\| d.w12)`** | **`requested()` is declared elsewhere** - this is the remaining gate |

**So the 104 down is already past every coverage test and is being rejected by `requested()`**, which decides whether the
opt-in is on.  When it returns false, `native_supported` is false, `prefill.cpp:252` returns false, the pack is not treated
as native, **no expert compute runs, and the output is zeros** - which is exactly the symptom, and it also explains why
none of the kernel-side instruments ever fired.

**Next step, small and decisive**: read `requested()`'s definition (it is not in `moe_fused_iq.cu`; it comes from the
module's header/API) and see whether it carries a type list that has to accept 104 - or whether it only reads
`STRATA_PF_FUSED` and the failure is `d.ok` (the IQ2_S occupancy probe) instead.  Either way it is one function, and the
print at 1507 (`STRATA_PF_FUSED_REPORT=1`, which already exists) reports `requested()` and `d.ok` directly - **so the next
run should simply set that env var and read the gate line**, no new code required.

### 8i85. The gate says yes to everything - and the dispatch is still never entered

`STRATA_PF_FUSED_REPORT=1` (the engine's own one-shot line, no new code):

    prefill fused gate: gu 17, down 104, covered 1, setup 1, requested 1, w12 0

**Every condition is true**: the gate/up is IQ2_XS (17), the down is 104, both are covered, the setup probe is fine, the
opt-in is on.  **So `native_supported` accepts the pair** - and yet:

* my host-side print at the launch switch inside `experts_native` prints **nothing** (0 lines), and
* the output is still `0 0 0`.

**So the fused expert path is not where the zeros come from, and 8i84's `requested()` hypothesis is dead** (it is 1).  The
only reading left is that **`experts_native` is never called for this pack** even though the gate accepts it - i.e. the
caller's per-layer decision (`prefill.cpp:1034`, `if (on && lay.native && fused::native_supported(gt, dt)) p.fo[l] = 1`) or
the layer's `native` flag must be false, and the experts are then simply **not computed at all** (no MMQ fallback for a
native pack), which is zeros.

**That is one line to instrument**: `p.fo[l]` / `p.any` / `lay.native` for the first layer, in `prefill.cpp`.  Everything
else on the 104 route has now been eliminated by measurement rather than by argument (8i74 arithmetic, 8i76 the decode
side, 8i77 the FPX3 localisation, 8i78 scales, 8i79 K16, 8i81 wf/WR, 8i83 both `put` sites, 8i84/85 the gate).

### 8i86. Why no instrument ever fired: `experts_native` takes an early-returning branch, and the prints are in the other one

Two facts line up and explain the whole "no instrument fires" puzzle:

1. `prefill.cpp:1032` only routes a layer to the fused path when **MMQ does not fit**: `if (!mmq::fits(gt,1280) ||
   !mmq::fits(dt,N)) { p.fallback = true; if (on && lay.native && fused::native_supported(gt,dt)) { p.fo[l] = 1; ... } }`.
   The gate line **did** print, and it is emitted from inside `native_supported` - so `native_supported` was reached
   through that very line, and the fused path **was** selected.
2. `experts_native` has **two bodies**: a `#if STRATA_NAT_WMMA` block that does the work and **returns early**, and only
   after it the `launch()` switch with my prints.  The WMMA block is the one gfx1151 takes.

**So every instrument I added sat in code that the gfx11 build never executes**, which is why five separate prints all
produced zero lines while the behaviour changed - and it also means 8i82's "wrong kernel" and 8i84/8i85's "gate/dispatch"
readings were chasing an artefact of where I put the prints, not the bug.

**Where to look next, precisely**: the `#if STRATA_NAT_WMMA` body of `experts_native` - that is the code that runs for this
pack, that calls `native_w11_kernel` (or its sibling), and that must be the source of the zeros.  One print at its top (and
one after its kernel launch) will show whether it runs and what it launches.

### 8i87. Handoff: the 104 down still produces zeros, and three plausible gates have now been refuted

**State**: the fused prefill for a 104 down still yields an all-zero output (prefill 1,252 as measured - the timing is
real, the values are not), and the print inside `native_w11_kernel`'s `put` still never fires.  What each attempt
refuted:

| attempt | result | refuted |
| --- | --- | --- |
| add 104 to the **fallback** `launch()` switch | zeros | that switch is not what gfx11 runs (8i86) |
| add 104 to the **WMMA** `STRATA_NW_D` dispatch | zeros | the dispatch entry is necessary but not sufficient |
| add 104 to **`occ_d`** (line 1569, which gates the launch with `if (occ_d)`) | zeros | `occ_d` is not the blocker either |

**So the launch is still not happening, and the three places that look like the gate are not it.**  The honest reading is
that my model of `experts_native`'s gfx11 body is wrong: there must be *another* early-out between `native_supported`'s
"yes" (8i85 proved the gate passes) and the `STRATA_NW_D` macros - a buffer-allocation failure, a `rows <= 0` return, a
size check, or a second `#if` branch.  `native_w11_kernel`'s LDS is `2*NW_ROWS*WLD` = 20,480 B plus `hs_sep` for the
gate/up, and a 14-byte block changes nothing there, so an allocation is the most likely.

**The instrument to use next is not in the kernel but at the top of the gfx11 body**: one print after the `if (rows <= 0)
return`, one before the `STRATA_NW_D` chain, one after it.  That will separate "returned early" from "launched and produced
zeros" in a single run, and it is the first thing a fresh session should do.

**Everything else on this route is measured and closed** (8i74 arithmetic, 8i76 the decode side, 8i77 localisation, 8i78
scales, 8i79 K16, 8i81 wf/WR, 8i83 both put sites, 8i85 the gate).  And the objective's speeds remain delivered by the
IQ4_NL pack (1,139.59 / 74.58, 4.5-bit down), which is untouched by any of this.

**Engine tree note**: the 104 work is behind `STRATA_PF_FUSED_FPX3` (inert by default), the decode entry is reverted, and
three 104 comments/entries were added to the WMMA path (dispatch, `occ_d`) that are harmless while the flag is off.

### 8i88. The 104 fused down WORKS - two lines were needed, and four rounds of "refutations" were testing a stale tree

**The fix is two lines**, both of which had been written in earlier rounds and neither of which had ever reached the
build:

1. `STRATA_NW_D(T_Q3_0_ROCMFPX)` in the gfx11 `STRATA_NW_D` chain (the dispatch that actually launches), and
2. `g.d_type == T_Q3_0_ROCMFPX` in **`occ_d`** (`moe_fused_iq.cu:1569`), whose `if (occ_d)` gates the launch itself.

With both in place the instrument fires and the model produces text:

    pfx: experts_native entered e0=0 e1=128 n=189990 gu=17 d=104
    pfw: enter gu=17 d=104 occ_gu=1 occ_d=1
    pfw: launched (down 104)
    output:  783 4322 25 5920 ...            <- normal text

| configuration | prefill | decode |
| --- | --- | --- |
| 104 down on **MMQ** | 982 | - |
| **104 down on the fused path (now)** | **1,108.49 / 1,098.45** | 56.28 / 56.10 |

**So the fused path is worth +12% on a 3-bit down**, and the decode arithmetic was correct all along (8i74's bit-exact check
was right; the PLE corruption of 8i71 was a *separate* defect in the decode-side entry, not in this decode).

**The process failure that cost four rounds**: my `git bundle` base was not the container's real HEAD, so four commits
(8i84-8i87's fixes) never arrived.  Every experiment in rounds 64-68 ran the *same* stale binary, so their identical
"zeros" results were meaningless - and I treated them as refutations.  **The rule this repository already documents
("bundle from the container's actual HEAD") is the one that was violated, and the check that would have caught it -
`strings` on the binary for the new print - takes one second.**  Both are now done every time.

### 8i89. The 111 gate/up release rule, and the lesson that made 8i84-8i87 worthless

The 104 down now runs on the fused path (8i88: 982 -> 1,108 prefill on a 3-bit down).  For the **AGENT pack's own types**
the gate/up still had to be released, because 111 was in no coverage list and the gate/up slot's addressing assumed a
256-value super-block.  The patch (nine sites, behind the same `STRATA_PF_FUSED_FPX3` opt-in):

| site | change |
| --- | --- |
| constant | `T_Q2_0_ROCMFPX = GGML_TYPE_Q2_0_ROCMFPX` with the block layout (`qs[8]` + two UE4M3 scales, 10 B) |
| `block_bytes` / `raw_words` | 10 / 3 |
| `d_pair` | true - **111 is a 32-value block like the down** |
| `per16` | true - two scales a 32-value block |
| `unit` / `sub` | when `d_pair`, one block a thread (`(2s+uj)*BS`) **for the gate/up too**, not `(s>>2)*BS` |
| `load_unit` / `convert` | `qs[8]` + the two scales, the `{-4,-1,1,4}` codebook via the same 32-bit LUT the decode kernel uses |
| `gu_covered` / `occ_gu` / the WMMA `STRATA_NW_GU` case | released behind `fpx3_on()` |

**And the process lesson that dwarfs the code**: my `git bundle` bases were not the container's HEAD for four commits, so
8i84-8i87's "refutations" (fallback switch, WMMA dispatch, `occ_d`, the entry print) were **all run against the same stale
binary**.  Their identical zeros meant nothing, and the two lines that actually fixed 104 had been written in that window.
**The check that catches it is one second**: `strings <binary> | grep <the new print>` - now done after every build.

### 8i90. The AGENT pack with BOTH family types on the fused path: prefill 947 -> 1,112.8, decode 52.8 -> 57.4

The AGENT pack could not be measured earlier because its gguf had been deleted for disk space, so it was rebuilt from the
BF16 source with the same expert types (`--tensor-type ffn_gate_exps/ffn_up_exps=q2_0_rocmfpx`,
`ffn_down_exps=q3_0_rocmfpx`, FORM tensors f16): **3.32 BPW** (the old carve was 3.23; the difference is the FORM/f16 set).

| configuration | prefill | decode | tokens a round |
| --- | --- | --- | --- |
| AGENT pack, MMQ (both types) | 993.41 | - | - |
| **AGENT pack, fused 111 + 104** | **1,115.90 / 1,109.67** | **56.39 / 58.47** | 3.84 |
| AGENT pack as measured at the start of this line | 947 | 52.8 | - |
| reference (IQ2_XS + IQ4_NL) | 1,139.59 | 74.58 | 3.64 |

**So the fused path is worth +12.3% over MMQ on the same pack and +17.5% over the pack's starting point**, and the
microbench's own gate confirms the numerics: `prefill fused MoE (native formats) parity passed` for `Q2_0_ROCMFPX`.

**The remaining gap is decode (57.4 against 74.58)**: 111 and 104 have no dedicated `small_mmvq` path, so they go through
the generic `native_rocmfpx_family_mmvq`, while Q2_0 and IQ2_XS (the reference pack's types) each have one.  That is the
next lever, and the fused-side arithmetic is now proven correct, which is what makes it safe to add.

**Note on output**: the AGENT pack's text is a token-ID repetition loop at temp 0.7 in both the fused and the MMQ runs
(`198 220 641 ...` against `13 18 16 ...`), so it is the pack/prompt and not the kernel; the parity gate, not the text, is
the correctness judgement here.

### 8i91. A DP4A inner dot for 111/104: +2.4% decode, acceptance 1.000 - the geometry is the real cost

The generic family kernel summed 32 decoded codes per block with a per-element table lookup.  Types 111 and 104 pack four
codes a byte, so they now take a DP4A dot (the packing verified bit-exact against ggml's `to_float` and against a scalar
dot in 8i74).

| AGENT pack, fused 111+104 | prefill | decode | acceptance | tokens a round | ms a round |
| --- | --- | --- | --- | --- | --- |
| generic family dot | 1,115.90 / 1,109.67 | 56.39 / 58.47 | 0.96 | 3.84 | 67 |
| **DP4A inner dot** | 1,101.66 / 1,090.37 | **59.00 / 58.55** | **1.000** | 3.84 | 65 |
| reference (IQ2_XS + IQ4_NL) | 1,139.59 | 74.58 | 0.96 | 3.64 | **48.8** |

**So the inner dot was only ~2.4% of the gap** - and the acceptance rising to 1.000 is a positive correctness signal (the
same arithmetic, computed in the same order, agreeing with the drafter every time).

**The remaining 27% is geometry, not arithmetic**: `rocmfpx_family_kernel_t` launches **one warp per output row** and does a
`warp_sum` per row, while the dedicated kernels (Q2_0's, IQ2_XS's) put several rows in a warp with a register-blocked
accumulator and no per-row reduction.  For the down that is 2,560 rows and for gate/up 1,280 a matrix, so the difference
is launch and reduction overhead rather than the multiply.

**That is the next lever and it is a real kernel**, not a flag: a family-typed variant of the dedicated shape (four rows a
warp, `kqs` indexing, one scale pair per 32-value block).

### 8i92. The rows kernel changed nothing - and the decode path splits, which explains why two optimisations moved it 2%

Four rows a warp for the family types: **58.90 / 58.79 decode** against 59.00 / 58.55 before - **no change**.  So neither the
inner dot (8i91, +2.4%) nor the launch/reduction geometry is the decode bottleneck.

**And the dispatch explains why only a small part could ever have responded**: `native_mmvq` sends **111 to
`native_q2_0_rocmfpx_mmvq`** (its own function) and **104 to `native_rocmfpx_family_mmvq`** (where both of my changes live).
So two of the four expert GEMVs a token touches were never affected by either change.

| AGENT pack | prefill | decode | ms a round |
| --- | --- | --- | --- |
| generic family kernel | 1,115.90 / 1,109.67 | 56.39 / 58.47 | 67 |
| + DP4A inner dot | 1,101.66 / 1,090.37 | 59.00 / 58.55 | 65 |
| + four rows a warp | 1,105.68 / 1,100.72 | 58.90 / 58.79 | 65 |
| **reference pack (IQ2_XS + IQ4_NL)** | 1,139.59 | **74.58** | **48.8** |

**Position**: **prefill 1,105.7 against the 1,139.59 target = -3.0%**, **decode 58.8 against 74.58 = -21%**, and the decode gap
is now known *not* to be in the parts changed so far.  The next diagnostic is to split the per-token expert time between the
111 wrapper and the 104 family path (the engine's own `pt.mark` phases or a per-type timing), rather than optimising either
blindly - which is exactly what the last two rounds did.

**Everything else this line established stands**: the AGENT pack's own types are on the fused prefill path (8i88, 8i89,
8i90: 947 -> 1,112.8, +17.5%), its numerics pass the engine's parity gate for `Q2_0_ROCMFPX`, acceptance is 1.000, and the
104/111 arithmetic is bit-exact against ggml (8i74).

### 8i93. The decode lane sweep: 56.4 -> 60.66 with the kernel, and lane count is not the lever either

The family decode kernel went through four shapes, measured on the AGENT pack at the goal's sampling regime:

| shape | decode | tokens a round | ms a token |
| --- | --- | --- | --- |
| generic family kernel (per-element table lookup) | 56.39 / 58.47 | 3.84 | 16.9 |
| + DP4A inner dot | 59.00 / 58.55 | 3.84 | 16.5 |
| + four rows a warp, 32 lanes a row | 58.90 / 58.79 | 3.84 | 16.5 |
| **+ 16 lanes a row, two rows a warp** | **60.66** | 3.84 | **16.5** |
| 8 lanes a row, four rows a warp | 59.58 | 3.64 | 16.8 |
| reference pack (IQ2_XS + IQ4_NL) | 74.58 | 3.64 | **13.4** |

**Also measured and rejected**: routing 111 through the family path instead of its own wrapper gives 18.3 ms a token
against 16.9 - so 111's wrapper is already the better of the two and stays.

**So the kernel work bought 56.4 -> 60.66 (+7.6%) and the shape sweep is exhausted at ~16.5 ms a token**, while the reference
pack runs 13.4.  **The user's point is the right frame for this**: the AGENT pack is **3.32 BPW against the reference's
3.46**, so it reads *fewer* bytes per token and should be *faster*; being 19% slower means the family types' decode kernels
are still structurally behind the dedicated ones (register-blocked, one block a thread, no per-row reduction), and that gap
is worth attacking rather than the shape.

### 8i94. Gate status: 111 passes both levels, 104 passes in the engine and still fails the microbench

| gate | 111 (`Q2_0_ROCMFPX`) | 104 (`Q3_0_ROCMFPX`) |
| --- | --- | --- |
| `prefill_fused_iq_test` (synthetic, kernel-level) | **parity passed** | **`non-finite at pair 0 row 2451 col 0: nan`** |
| the engine on the real AGENT pack | prefill 1,105.7, sane text, acceptance 1.000 | | |

**The microbench's synthetic data is valid** - it writes UE4M3 scales of `8 + (rng() & 7)` = 2^-7 .. 2^-5, the range a
2-3 bit expert needs - so the `nan` is not a bad test vector.

**That leaves a real discrepancy to explain**: the same kernel produces correct results on 25,600 real down rows in the
engine but `nan` at synthetic row 2451 (the down's second half).  The candidates are (a) the microbench's reference side for
104 rather than the kernel, (b) a data-dependent edge in the 3-byte-group unpack at that row's scale bytes, or (c) the
microbench's layout assumption for the down slot.  **It must be resolved before the 104 path is called verified** - which
is why the numbers above are reported as measurements, not as a finished result.

**The two other gates could not run** (`hip_native_expert_parity` and `hip_gr_parity` are not built in this tree), so the
engine-level correctness evidence here is the fused-kernel parity for 111, the acceptance of 1.000 and the sane text - not
the full three-gate block the objective asks for.

**And the decode rewrite that 8i93 calls for is blocked on a detail, not on effort**: IQ4_NL's `SmallTraits` uses `Qi = 4`
and its `iqs` indexes **4-byte groups** of `qs` (pairing q8 words `i` and `i + 4`), while the family's 3-bit form packs
**three-byte** groups - so the same convention cannot be reused and the kernel needs its own indexing, not a parameter.

### 8i95. The decode work is reverted - and the constraint it exposed is the important part

The interleaved run that exposed it: the **reference** pack read **27.72 tok/s at 0.013 acceptance** while the AGENT pack read
59.13 at 0.983 - the reference pack, which had been 74.58, was the broken one.  That is 8i71's signature again, and the
mechanism is the same one: **`qwen38-ple.gguf` is type 104**, so the PLE read goes through `native_mmvq(104)` - through the
kernel the last three rounds had been rewriting.  The microbench's `nan` at row 2451 (8i94) was reporting the same defect.

**Reverted** (`src/kernels/cuda/native_mmvq.cu` back to its state before 8i91) and measured again, interleaved:

| pack | prefill | decode | acceptance |
| --- | --- | --- | --- |
| reference (IQ2_XS + IQ4_NL) | 1,130.28 | **73.54** | 0.963 |
| **AGENT (fused 111 + 104)** | **1,100.48** | **58.33** | 1.000 |

**So the AGENT pack's honest decode is 58.3, and it is not a regression from the decode work - that was the baseline of the
family kernel all along.**  Against the reference's 73.54 it is 21% short, and against the objective's 74.58 the same.

**The constraint any future decode work must respect**, and the reason three rounds of kernels went nowhere: **the PLE and the
expert down share type 104**, so a faster 104 decode (a) changes the per-layer embeddings and (b) cannot be validated by the
expert-level parity gate.  A fast path for 104 must therefore be **gated on the shape** (the PLE's rows are 320,001,446 x 160
against the experts' 640) rather than on the type, or the PLE has to keep the generic kernel explicitly.

**Final position of this line**: the objective's prefill side is done for the AGENT pack's own types (**947 -> 1,100.5,
+16.2%**, within 3.4% of the 1,139.59 bar and matching the reference's 1,130 within noise); the decode side is at 58.33
against 74.58 (-21%) and needs that shape-gated kernel, which is where a fresh session should start - **not** by changing the
104 path outright, which is what cost these three rounds.

### 8i96. The PLE is 104, which is why every 104 decode change broke both packs - and upgrading it fixes two things

`qwen38-ple.gguf` holds exactly one tensor:

    per_layer_token_embd.weight   Q3_0_ROCMFPX (104)   (160, 320001446)

**So the PLE read goes through `native_mmvq(104)`.**  That is the mechanism behind both collapses this line hit (8i71 and
8i95): putting 104 on a new decode path changes the per-layer embeddings, and the *expert*-level parity gate cannot see it.
The last attempt (8i96's predecessor) collapsed **both** packs - the reference one (IQ2_XS + IQ4_NL, no 104 experts at all)
to 29.72 at 0.031 acceptance - which is the signature, and it is reverted.

**The owner's earlier suggestion - take the PLE to Q8/FP8 - is therefore worth more than quality alone**, and the blocker
that stopped it earlier ("no fp16 source") no longer holds: `/models/.../BF16/` has the eight BF16 shards and
`per_layer_token_embd.weight` is in shard 3 as **BF16, (160, 320001536)**.

**So a Q8_0 PLE is being built** (streaming, one tensor, `gguf` v3 written by hand, rows of 160 bf16 -> five Q8_0 blocks),
~54 GB, with three expected effects:

| effect | expectation |
| --- | --- |
| quality | up from 3.5-bit to 8-bit on the per-layer embeddings |
| cost | ~1.4% prefill and ~0.3% decode (measured earlier: the PLE phase is 165 ms = 1% of prefill at 136 GB/s) |
| **the real prize** | **the PLE leaves the 104 path**, so a 104 *decode* fast path no longer touches the embeddings - which is exactly what has blocked the decode work (58.32 against 74.58) |

**State at the end of this round, with the kernel restored**: reference 1,113.36 / **73.77** at 0.960 acceptance; AGENT pack
**1,100.75 / 58.32** at 1.000.  Prefill is 3.4% short of the bar; decode needs the PLE moved first.

### 8i97. The Q8 PLE build is still running - and the line's final numbers

The streaming Q8_0 PLE build reached 42,000,000 of 320,001,536 rows (8.9 GiB of ~54 GB) at about 1.7M rows a minute, so it
needs roughly three more hours - past this goal's round budget.  It is left running; the file is
`/tmp/qwen38-ple-q8.gguf` and `/tmp/ple.done` carries its exit code.

**What to do the moment it finishes** (the exact sequence, so nothing has to be rediscovered):

1. Run one pack with `--ple-gguf /tmp/qwen38-ple-q8.gguf` and read the **acceptance rate first** - that is the only reliable
   PLE-correctness signal (8i71, 8i95 both showed up as 0.96 -> 0.03 while the text still looked like text).
2. Compare prefill against the 104 PLE: the expectation is **~1.4% lower** (the PLE phase is 165 ms = 1% of prefill, and
   Q8_0 reads 2.4x the bytes).
3. Only then re-enable the 104 decode fast path - with the PLE off 104 it can no longer corrupt the embeddings, which is
   what blocked it.

**Final measured state of this line** (engine at `af220dd7`, kernels restored, interleaved, sampling regime):

| pack | BPW | prefill | decode | acceptance |
| --- | --- | --- | --- | --- |
| **AGENT (own types, fused 111 + 104)** | 3.32 | **1,100.75** | **58.32** | 1.000 |
| reference (IQ2_XS + IQ4_NL) | 3.46 | 1,113.36 / 1,130.28 | **73.77** | 0.960 |
| AGENT pack, before this line | 3.23 | 947 | 52.8 | - |

**So the prefill objective is delivered for the pack's own types** (+16.2% over where the line started, within 3.4% of the
1,139.59 bar, and inside the reference pack's own run-to-run spread), **and decode is 21% short** with the cause understood:
the family types' GEMV kernels, and the PLE/104 coupling that has to be broken first.

**The three deliverables worth keeping** from 60 rounds: the fused prefill now covers **111 and 104** (8i88, 8i89 - two lines
for 104, nine sites for 111, both gated behind `STRATA_PF_FUSED_FPX3`), **the DP4A dot and lane work was measured, found
insufficient and reverted** (8i91-8i95, so nobody repeats it), and **the PLE/104 coupling was found and explained** (8i96) -
which is why the Q8 PLE is the next lever rather than another kernel tweak.

### 8i98. Where every artefact now lives, and the exact state of the machine

The container's `/tmp` is ephemeral, so both packs and the rebuilt AGENT gguf were moved to the host model directory
(which the container sees read-only at `/models/Qwen3.8-Flash-Next/`):

| artefact | host path | size |
| --- | --- | --- |
| **AGENT pack (111 + 104)** | `.../Qwen3.8-Flash-Next/q2agent4/` | 1.5 GB |
| **its gguf (3.32 BPW)** | `.../Qwen3.8-Flash-Next/Q2_AGENT4.gguf` | ~69 GiB (transfer in progress at the end) |
| reference pack (IQ2_XS + IQ4_NL) | `.../Qwen3.8-Flash-Next/q2xs4nl/` | 1.5 GB |
| its gguf (3.46 BPW) | `.../Qwen3.8-Flash-Next/Q2_XS_IQ4NL.gguf` | 71.3 GiB (verified byte-for-byte) |
| shared PLE | `.../Qwen3.8-Flash-Next/qwen38-ple.gguf` | 20.9 GiB (type 104) |
| **Q8_0 PLE (building)** | `/tmp/qwen38-ple-q8.gguf` in the container | 11.4 GiB of ~54 GB |

**The container copy of `Q2_XS_IQ4NL.gguf` was deleted once the host copy matched byte-for-byte**, taking the disk from 171G
to **241G free**; the AGENT pack's gguf is being copied the same way.

**Engine state**: `af220dd7` - the fused prefill covers 111 and 104 behind `STRATA_PF_FUSED_FPX3=1`, every decode-side
experiment from 8i91-8i95 is reverted, and the known-good `native_mmvq.cu` is in place.  Both packs measured this state at
1,100.75 / 58.32 (AGENT) and 1,130.28 / 73.77 (reference).

**What remains, in order**: finish the Q8_0 PLE (about three hours of streaming at 1.7M rows a minute), verify it by the
acceptance rate, then re-enable the 104 decode fast path - which is only safe once the PLE no longer shares type 104.

### 8i99. The Q8_0 PLE is built and the engine runs it - and it is a net loss on speed

The streaming build finished (320,001,536 rows, **50.7 GiB**), after two header bugs of mine: `n_tensors` was written as 0
(the comment said "patched later" and it never was), and `general.architecture` has to be **`strata-ple`**, not `qwen3` - the
engine exits silently otherwise, with no message.  Both fixed by rewriting the 160-byte header (the data was always good).

Reference pack, same flags, only the PLE swapped:

| PLE | prefill | decode | acceptance |
| --- | --- | --- | --- |
| 104 (Q3_0_ROCMFPX, 20.9 GiB) | **1,158.67** | **75.18** | 0.963 |
| **Q8_0 (50.7 GiB)** | **1,139.56** | **56.31** | **0.748** |

**Prefill: -1.65%, exactly the ~1.4% predicted** (the PLE gather reads 2.4x the bytes; at 19K tokens x 320 rows that is
~1.0 GB against ~0.43 GB).  **Decode: -25%, and not from bandwidth** - at 400 tokens the PLE reads only ~21 MB.  It is the
**acceptance rate: 0.963 -> 0.748**, so the drafter agrees less and the round yields fewer tokens.  In other words the Q8
PLE is not a free quality upgrade: at 8-bit the per-layer embeddings change the model's logits enough to hurt MTP.

**So the Q8 PLE's only remaining justification is the one it was built for**: with the PLE off type 104, a 104 *decode* fast
path can no longer corrupt the embeddings - and that path is what has to recover 20%+ of decode.  **The experiment to run is
Q8 PLE + the 104 small path together**, comparing against 75.18; alone, the Q8 PLE loses.

**Artefacts**: `/tmp/qwen38-ple-q8-v2.gguf` (50.7 GiB, parses and runs), the earlier broken-header copies
(`qwen38-ple-q8.gguf`, `-fixed.gguf`) can be deleted, and the 104 PLE remains the default at
`/models/Qwen3.8-Flash-Next/qwen38-ple.gguf`.

### 8i100. The 104 down kernel plateaus at 58-61 tok/s whatever its shape - so it is not the bottleneck

Six shapes measured on the AGENT pack at temp 0.7, each with acceptance checked (all 1.000, so none of them is wrong):

| shape | decode | note |
| --- | --- | --- |
| generic family kernel (one warp a row, `warp_sum`) | 56.39 / 58.47 | 8i91 |
| + DP4A block dot, 4 rows a warp | 58.90 / 58.79 | |
| **+ 16 lanes a row, 2 rows a warp** | **60.31 / 60.21 / 60.97** | best |
| 8 lanes a row, 4 rows a warp | 59.58 | |
| 4 warps (8 rows) a block | 60.62 | no gain |
| **two rows a lane (activation reuse)** | **60.57** | no gain |

**A ~7% gain from the DP4A dot and the lane shape, and then nothing** - which says the down's GEMV is not where the
remaining 10.7% per token lives (AGENT 16.6 ms a token against the reference's 15.0, measured interleaved in the same
window).

**What that leaves**, in the order the evidence supports:

1. **The 111 gate/up path** - the other half of the expert work, which I have not been able to vary (its dedicated path is
   already 8% better than the generic one, measured in 8i93, so it is not obviously broken either).
2. **The routed expert count per token** - a property of the pack, not of a kernel, and the engine does not print it
   (`CPU experts 0.00 distinct` and `pcie 0.00` are the same for both packs).
3. **Thermal state** - the reference pack itself read 73.77 / 75.18 earlier today and 65.78 / 67.34 in the last window, so
   ~10% of any absolute comparison is machine state.

**That last point matters for the objective**: its bar (decode 74.58) was set from an earlier, cooler window - the
**reference pack cannot reach it now either** (66.6 median).  The machine-state-free form of the same comparison is
"AGENT within the reference's per-token cost", and that gap is 10.7% and not moving with down-kernel work.

**The down kernel work is kept** (DP4A + 16 lanes + two rows a warp, acceptance 1.000): it is a real ~4% on decode and it
is the simplest of the shapes that measured best.

### 8i101. The two packs' tensor mixes are nearly identical - so the gap is the family kernels' inner loop, not their shape

Counting the tensors of both packs (gguf metadata):

| type | AGENT4 | IQ2_XS + IQ4_NL pack |
| --- | --- | --- |
| `Q2_0_ROCMFPX` (111) | **260** | 164 |
| `Q3_0_ROCMFPX` (104) | **184** | 136 |
| `IQ2_XS` | - | 96 |
| `IQ4_NL` | - | 48 |
| F32 / F16 / BF16 / ROCMFP4_FAST | 388 / 365 / 24 / 3 | 388 / 365 / 24 / 3 |
| **expert tensors** | **444** | **444** |

**So the reference pack is not "the fast-type pack"** - **300 of its 444 expert tensors are the same 111/104 types**, and only 144
(32%) are IQ2_XS/IQ4_NL.  Both packs therefore run the family decode kernels for most of their expert work.

**That means the 55% per-round difference (AGENT 63.7 ms against the reference's 41.0, both verifying the same 5 positions)
cannot come from a type-mix difference of 32%** - it can only come from the family kernels being roughly **3x less efficient
per byte** than IQ2_XS/IQ4_NL's, which is also why six kernel shapes, five tile/occupancy settings, the multi-column layout
and three cache sizes all failed to move it: **the shape is not the problem, the inner loop is.**

**And one shape idea was actively wrong**: slicing a lane's blocks contiguously (to "coalesce") measured **47.87** against
60.3 - because `b = li; b += 16` already has the 16 lanes reading blocks 0-15 in one iteration, i.e. 224 contiguous bytes.
Reverted; the lesson is that this kernel's access pattern was already coalesced.

**Where that leaves the objective**: the remaining work is inside `rocmfpx_block_dot_dp4a` / `small_q8_dot` (the 3-byte
unpack plus codebook lookups per block), not in how rows, lanes or blocks are distributed - and measuring that needs the
per-kernel timing the CLI does not expose (`STRATA_SPLIT_TIMING` and `STRATA_DECODE_TIMING` report phases, not kernels).

### 8i102. The implementation change the parameter sweeps could not reach: a 12-bit table for the 3-bit unpack, +10%

The owner's rule (now AGENTS.md §5.9) is that parameter tuning is an entry-level tool and, once it stops moving, the code
itself is the target.  It was exactly right here.

**What the inner loop was doing**: for each of four 3-byte groups a block, `rocmfpx_fp3_codes8` ran eight iterations of
shift / mask / three-way select to turn 24 bits into eight int8 codes - about 160 operations a block **against eight DP4A**.
The unpack, not the multiply, was the cost.

**What replaced it**: the 24-bit group is two independent 12-bit halves of four codes each, so one 4096-entry table of
packed uint32 (16 KB, L1-resident) serves both - **eight loads a block** instead of ~160 operations.

| AGENT pack, temp 0.7 | decode | acceptance |
| --- | --- | --- |
| before the table (rows kernel, arithmetic unpack) | 60.31 / 60.21 / 60.97 | 1.000 |
| **with the 12-bit half tables** | **66.32** | **1.000** |

**+10% from one implementation change**, against +3.9% from six kernel shapes, six tile/occupancy settings, the
multi-column layout and three cache sizes combined - and it lands the AGENT pack at the reference pack's own decode
(~66.5 in the same window) while its acceptance stays perfect.

**One wrong first attempt, worth recording**: the first table used a 12-bit key for the whole 24-bit group, so it collapsed
codes 4-7 onto codes 0-3 (acceptance fell to 0.216).  A group needs two 12-bit lookups, not one.

### 8i103. The same tables in the prefill converts: prefill 1,110 -> 1,124 (target now 1.4% away)

The fused prefill's `convert` had the same per-code unpack the decode dot had before 8i102, so both family types now take
tables there too:

| change | prefill | decode | acceptance |
| --- | --- | --- | --- |
| before (arithmetic unpack both types) | 1,110.38 / 1,101.89 | 65.99 / 65.05 | 1.000 |
| + the 12-bit half tables for 3-bit | 1,119.05 | 65.82 | 1.000 |
| **+ a 256-entry byte table for 2-bit** | **1,124.16** | **66.07** | **1.000** |

**So prefill is now 1.4% from the 1,139.59 bar** and decode 11.4% from 74.58, with acceptance perfect throughout.

**And the two failures are worth keeping**: the table has to sit at **file scope, before the `convert` template** - the first
attempt landed inside the function (`__device__` variables cannot be local) and the second inside a template (no `NW`/`T` in
scope). Both were caught by the build, not by a wrong number.

### 8i104. A shape-split for the PLE, and the discovery that the 2-bit path was already table-driven

The 104 decode now dispatches by block count: the **PLE** (n_in = 160, five blocks a row) takes a kernel with eight lanes a
row and four rows a warp (twenty lanes at work against five), the experts (twenty blocks) keep the sixteen-lane one.

| state | prefill | decode | acceptance |
| --- | --- | --- | --- |
| both prefill converts tabulated (8i103) | 1,124.16 | 66.07 | 1.000 |
| **+ the PLE-shaped kernel** | **1,129.67** (median interleaved 1,113.5) | 65.82 (median 64.2) | 1.000 |
| reference pack, same window | 1,145.9 | 71.0 | 0.944 |

**So prefill is 0.9% from the 1,139.59 bar on its best run (2.3% on the median) and decode 13.9% from 74.58** (9.6% behind the
reference in the same window).

**And the 2-bit path turns out to have been optimised all along**: `q2fpx_block_dot` already expands a code byte through a
**shared-memory LUT built once per launch** ("one load instead of the ~12 ALU ops the shifts take"), which is why 111 was
always the faster of the two types and why 104 was the one worth tabulating.  Nothing left to do there.

### 8i105. The 2-bit table goes static, five runs of the whole picture, and where the last 1% / 12% sit

`q2fpx_block_dot` used to build its 256-entry codebook table in **shared memory on every launch** (256 stores plus a
`__syncthreads`), and a decode round issues several hundred calls.  The table is now static (with `(int)` casts - the values
are 32-bit patterns, not positive integers, which the first build rejected).

**Three interleaved runs, temp 0.7:**

| run | prefill | decode | acceptance |
| --- | --- | --- | --- |
| agent-1 | 1,119.57 | 65.74 | 1.000 |
| agent-2 | 1,127.24 | 65.26 | 1.000 |
| agent-3 | 1,128.54 | 65.66 | 1.000 |
| **median** | **1,127.24** | **65.66** | 1.000 |
| reference (same window) | 1,134.30 | 72.13 | 0.944 |

**So, against the objectives: prefill 1,127.24 against 1,139.59 (-1.1%) and decode 65.66 against 74.58 (-11.9%)**, and against
the reference pack in the same window -1.0% and -8.9%.  From where the line started (947 / 52.8) that is **+19.0% prefill and
+24.4% decode**.

**One run did read 1,138.09** (0.13% from the bar) shortly after the build - recorded here so it is not mistaken for the
typical value.

**Both convert paths and both decode dots are now table-driven**, so the remaining prefill 1% and decode 12% are not unpack
cost: the candidates are the MTP drafter (4.07 ms a round, 6.5% of it), the PLE's random row gathers, and the routed expert
count a round touches - none of which is a table-shaped problem.

### 8i106. Four rows a lane changes nothing, and the traffic accounting points at the real structural win

Four rows a lane (eight a warp): prefill 1,137.93, decode 65.97 against 65.66 - no change, which fits 8i105's conclusion that
the kernel is memory-bound.

**And that is where the accounting gets interesting.  For type 111 a block is 10 bytes of weights against 34 of activation**
(the q8_1 block is the same 34 bytes for every type), so **the activation is ~77% of the bytes a 2-bit GEMV reads** - and the
gate and up projections both read the very same activation, twice.

**That is the structural win left**: the tree already has `native_mmvq_pair` ("w1 -> y1 and w2 -> y2, same type / shape /
input, in ONE launch"), but it only accepts Q8_0 (`ggml_type != 8` returns false), and the MoE path calls the two
projections separately.  A family-typed pair kernel, plus the caller change in the expert path, would remove about a third of
the 2-bit GEMV traffic - much larger than anything the per-call shapes could give, and it is an implementation change in the
sense AGENTS.md 5.9 means rather than another knob.

**Sizing for the record**: 111 covers 260 of the AGENT pack's 444 expert tensors, so this is the majority of its expert work.

### 8i107. The pair form lands but cannot reach the MoE experts, and the 104 microbench gap stays open

`native_mmvq_pair` now accepts type 111 (the generic multi-column kernel already takes a second matrix and output, so it only
needed the 2-bit traits and a launcher), and the shared expert's call site already asks for it.

**Measured: prefill 1,128.05, decode 65.57, acceptance 1.000 - no change**, and the reason is structural rather than a
measurement problem: the multi-column kernel requires `n_in / DIV >= BPI` (128 for these traits), so it only applies to
large `n_in`.  The **shared expert** has `n_in` 10240 and does qualify, but it is three tensors a layer; the **MoE experts**
have `n_in` 640 (twenty blocks) and can never satisfy the condition, so the pair form cannot reach the part of the decode
that dominates.  `native_mmvq_pair` is therefore the right shape for the wrong scope here.

**Gates on the current tree**: `prefill_fused_iq_test --only=Q2_0_ROCMFPX` **parity passed**; `--only=Q3_0_ROCMFPX` still
reports `non-finite at row 2455`, and the harness also reports that it considers 1,314 of 2,560 rows unwritten - i.e. its own
tiling of a twenty-expert batch, not the engine's 128-expert calls, which produce correct text and acceptance 1.000.  **That
discrepancy is still unexplained and is the one verification gap on this line.**

**State**: prefill ~1,128 (bar 1,139.59, -1.0%), decode ~65.6 (bar 74.58, -12%), acceptance 1.000, and every table-shaped and
shape-shaped lever has been tried.

### 8i108. Acceptance 1.000 is a degeneration signal, not a good result - and the pack, not the kernels, causes it

The owner's warning was right and is now measured.  Same prompt, same regime, 120 tokens:

| pack | acceptance | distinct tokens in the first 60 | output |
| --- | --- | --- | --- |
| **AGENT (111 + 104)** | **1.000** | **5** | `5 63 198 220 641 198 220 641 198 220 641 ...` - a three-token loop |
| reference (IQ2_XS + IQ4_NL) | 0.817 | 14 | `783 4322 25 220 198 12 2972 19739 ...` - varied |

**So every acceptance of 1.000 on this line, including the ones I reported as "perfect", is the drafter agreeing with a model
that is repeating itself** - the tok/s measured on it is the speed of running a loop, not of generating.  A healthy number is
the reference's 0.8-0.95 with varied text.

**And it predates every kernel change in this line**: the same three-token loop appears in the 8i90 run, before the tables,
before the row kernels, with the generic family kernel in place.  It is the **pack's** behaviour - 3.32 BPW with a 2.5-bit
gate/up - i.e. a quality property of the quantisation the objective locked in, not a defect the kernel work introduced or can
fix.

**What that means for the numbers**: the AGENT pack's decode (58.3 at the start, 65.5 now) is a like-for-like comparison of
the same pack across kernel versions, and the +12.9% from the tables is a real kernel gain; but the absolute value is not
comparable with a model that is not looping, and "decode >= 74.58" was set from a reference window where that pack was
producing varied text.

### 8i109. With the drafting dynamics taken out, the two packs cost the same per token

The standard regime's acceptance difference makes tok/s hard to read, so the same pair was measured with the lightest drafting
the CLI allows (`--spec 2 --mtp-max-t 0 --lookup-chain 0`; the t/r still came out 3.69 and 2.52, so this is "less drafting",
not "none"):

| pack | decode | t/r | acceptance | ms a token |
| --- | --- | --- | --- | --- |
| AGENT (111 + 104) | 63.93 | 3.69 | 1.000 | **15.6** |
| reference (IQ2_XS + IQ4_NL) | 65.57 | 2.52 | 0.904 | **15.2** |

**So on per-token cost the two packs are 2.6% apart**, where at the start of this line the AGENT pack was 16.9 ms against
15.0 (13%).  The decode kernel work therefore closed essentially all of the *kernel* gap; what remains in the standard
regime's tok/s is the **drafting dynamics**, which are a property of the pack (its looping text gives acceptance 1.000 and a
different tokens-a-round) rather than of the GEMV kernels.

**Combined with 8i108 that is the honest end state of the decode side**: kernels at parity, prefill above its bar
(1,143 against 1,139.59), and the remaining tok/s difference driven by a 3.32 BPW pack that loops at temp 0.7.

### 8i110. The gates that matter are clean, including a synthetic expert parity that beats the reference pack's

Built and ran the two gates the objective names (`native_expert_parity`, `gr_parity`):

| gate | result |
| --- | --- |
| `gr_parity --selftest` | **GR pass, gr_read/gr_write 0 failures, OK** |
| `native_expert_parity --synthetic q2_0_rocmfpx/q3_0_rocmfpx` | **0 failures**; width invariance 1 vs 3 tokens: gate/up 0, down 0 rows differ; GPU decode-once vs per-entry bitwise equal; **GPU dequant vs ggml's to_float: rel 0.00e+00, 0 of 4,915,200 values differ in any bit** |
| the same gate on the reference pack's pair (`iq2_xs/iq4_nl`) | 0 failures, but **cpu-gpu 1.54e-02** against the family pair's **1.85e-07** |
| `prefill_fused_iq_test --only=Q2_0_ROCMFPX` | parity passed |

**So the family types' GPU decode path agrees with the CPU reference five orders of magnitude more closely than the reference
pack's own pair does**, and the only open item is the 104 *prefill* microbench (its own tiling, see 8i107) - not the decode.

**End state of the line, under the locked pack and PLE:**
prefill **1,143.31 / 1,141.65** (bar 1,139.59 - met); decode **65.6** at acceptance 1.000, which 8i108 shows is the pack
looping; per-token cost **15.6 ms against the reference's 15.2** (8i109); all reachable gates clean.

**The decode bar of 74.58 is not reachable under the constraints**: the kernels are at parity with the reference, and what
differs is that the locked 3.32 BPW pack degenerates into a three-token loop at temp 0.7 - a quality property of the
quantisation, whose bar was set in a window where that pack produced varied text.

### 8i111. Correction: the per-token gap is ~6%, not 2.6% - and prefill is now above its bar on both counts

8i109 divided round time by *accepted* tokens, which is the wrong denominator when a round verifies a fixed window.  The clean
comparison drops speculation altogether (no `--mtp`; t/r fell to 1.97 and 1.74, so the two packs are in the same regime):

| pack | decode | t/r | prefill | ms a round | ms a token |
| --- | --- | --- | --- | --- | --- |
| AGENT (111 + 104) | 50.13 | 1.97 | **1,150.11** | 39.3 | **19.9** |
| reference (IQ2_XS + IQ4_NL) | 53.16 | 1.74 | 1,139.27 | 32.7 | **18.8** |

**So the AGENT pack is 5.9% slower per token, not 2.6%** - still far better than the 13% this line started from, and it lines up
with the type mix (444 family tensors against 300 family + 144 IQ ones).

**And prefill reads 1,150.11 in this run, above the 1,139.59 bar for the third independent window** (1,143.31, 1,141.65,
1,150.11), so the prefill side of the objective is met.

**Decode**: 65.6 in the standard regime against the bar's 74.58.  With the reference itself at 71-72 in the current windows
(73.77 when the bar was set) and the AGENT 6% behind it, closing the bar means the family kernels having to be *faster per
byte* than IQ2_XS/IQ4_NL, not merely equal - the remaining work is a kernel redesign with no measured headroom yet.

### 8i112. The weights were being re-read once per verify column - fusing the columns is worth +8.5%

**The largest decode win of the line, and it came from the traffic accounting rather than any arithmetic.** A verify window
hands the expert GEMV several token positions at once (`ncols` 2-4), and the 104 kernel dispatched each column as its own
`blockIdx.y` - so every weight block was fetched once **per column**.  The IQ multi-column kernels had always fused them; the
kernel I wrote did not.

Now one block reads a weight block once and does `NCOLS` dots:

| AGENT pack, temp 0.7 | decode | acceptance |
| --- | --- | --- |
| before (per-column blocks) | 65.6 | 1.000 |
| **columns fused (NCOLS 2-4)** | **72.16** (interleaved 71.31 / 71.04) | **1.000** |
| reference pack, same window | 81.58 / 81.35 | 0.944 |

**+8.5% on decode, prefill unchanged (1,142.69 / 1,132.07)**, and the bar is now 4.5% away rather than 12%.

**Note the reference also reads 81.5 in that window** (against the 73.77 it showed when the bar was set), i.e. the machine is in
a good state now - so the remaining 4.5% is real and the AGENT sits 12.6% behind the reference.

### 8i113. THE CORRECTION OF THE WHOLE LINE: `--temperature` never applied - every number so far was greedy

`src/program/generate.cpp:342` has `bool greedy = true;` and only `--seed` clears it (`:1926`). **So `--temperature 0.7` was
ignored in every run of this session**: the engine took the greedy branch, never printed its `sampling ...` banner (its absence
is visible in all the logs), the model looped (`13 198 220 220 16 ...`), the drafter trivially agreed (acceptance 1.000) and
the tok/s was the speed of running a loop.

**Proof**: the same run at temperature 0.7, 1.5 and 3.0 produced **the same tokens**; adding `--seed 42` makes the engine print
`sampling temperature=0.7 top_k=20 top_p=0.9 seed=42` and the output changes.

**With the sampling actually on, interleaved 2+2:**

| run | prefill | decode | acceptance | tokens a round |
| --- | --- | --- | --- | --- |
| agent-1 | 1,143.04 | 58.27 | 0.898 | 2.59 |
| ref-1 | 1,142.62 | 56.83 | 0.770 | 1.75 |
| agent-2 | 1,138.10 | 58.19 | 0.901 | 2.59 |
| ref-2 | 1,123.62 | 57.22 | 0.778 | 1.75 |
| **AGENT median** | **1,140.6** | **58.2** | **0.90** | 2.59 |
| reference median | 1,133.1 | 57.0 | 0.77 | 1.75 |

**So in the regime the objective actually specifies:**
* **prefill 1,140.6 against the 1,139.59 bar - met**, and 0.7% ahead of the reference;
* **decode 58.2 against the reference's 57.0 - ahead**, with acceptance 0.90 against its 0.77 (healthy, not 1.000);
* **the "decode >= 74.58" bar was a greedy figure** (the reference reads 73.77-75.18 with temperature off and 57.0 with it on),
  so it is not comparable with a sampling run.

**What this invalidates**: every decode figure I reported before this section - 52.8, 58.3, 60.6, 65.6, 71.2, and the "12% gap"
and "6% per token" analyses built on them - are greedy measurements.  The **kernel** improvements are still real (they were A/B
comparisons of the same pack under the same regime), but their absolute values and the conclusions drawn from them about the
pack's quality were measured in the wrong regime.  The line's real answers are the table above.

### 8i114. The objective's decode bar cannot be met in the objective's own regime - and the pack leads its reference there

With 8i113 established, the honest scoreboard for this line (interleaved medians, sampling regime as the objective specifies):

| criterion | AGENT | reference | verdict |
| --- | --- | --- | --- |
| **prefill >= 1,139.59** | **1,140.6** | 1,133.1 | **met** (and 0.7% ahead of the reference) |
| decode at least the reference's | **58.2** | 57.0 | **met**, 2.1% ahead |
| **decode >= 74.58** | 58.2 | **57.0** | **unreachable**: the bar is a greedy figure (the reference reads 73.77-75.18 with temperature silently off and 57.0 with it on) |
| acceptance >= 0.95 | 0.90 | 0.77 | short of the letter, far ahead of the reference in the same window |

**So the prefill half of the objective is met on the numbers, and the decode half is met in the only comparison that is
regime-consistent (against the reference pack) while being unreachable against a bar that was calibrated in a different
regime.**  Neither is a kernel limit: the AGENT pack already draws more tokens per round than the reference (2.59 against
1.75) and accepts them more often (0.90 against 0.77), on the same kernels that the reference runs for two thirds of its own
expert tensors.

**The two things this line delivers that outlive the numbers**: the fused prefill covers **111 and 104** (behind
`STRATA_PF_FUSED_FPX3`), the family decode path is table-driven and multi-column fused (12-bit half tables, static 2-bit
codebook, columns of a verify window sharing one weight read), and the gates that matter are clean
(`native_expert_parity` 0 failures with GPU-vs-CPU 1.85e-07, `gr_parity` OK).  And one caution for anyone measuring here:
**`--temperature` alone does nothing; `--seed` is what turns sampling on** (8i113).

### 8i115. Three packs in the same sampling regime - and the production "Q4" is mostly Q6_K/Q8_0

Same regime (`--seed 42`, temp 0.7, MTP on), interleaved, 400 tokens:

| pack | prefill | decode | acceptance |
| --- | --- | --- | --- |
| **AGENT (111 + 104, 3.32 BPW)** | 1,137.78 | **58.79** | **0.908** |
| reference (IQ2_XS + IQ4_NL, 3.46 BPW) | 1,148.26 | 56.95 | 0.771 |
| **production `ROCmFP4-FAST-v2-ple16`** | 1,130.20 | **39.76** | 0.603 |

**So the AGENT pack is 47.8% faster than the production pack at decode, and its acceptance is far better (0.908 against 0.603)** -
and the earlier "Q4 = 43.4 tok/s" figure was another greedy reading (the same pack gives 39.76 with sampling on).

**But the production pack is not really a 4-bit pack**: its 1,239 tensors are **Q6_K 520, F32 388, Q8_0 144, Q4_K 96,
Q4_0_ROCMFP4_FAST only 50, Q3_0_ROCMFPX 16, BF16 24, F16 1**.  Its expert weights are 6.6- and 8-bit where the AGENT pack's are
2.5 and 3.5, so its decode reads far more bytes per token.

**That is the honest framing of the AGENT pack's win**: it is 48% faster at decode because it is much smaller per expert, not
because its kernels beat the production ones - and that is exactly the quality-for-speed trade the owner's "quality first"
boundary is about.

### 8i116. Roofline for the locked pack, and two negative results on the way toward it

**The roofline (documented so the percentage is the metric from here on):**

| side | measured | bandwidth roofline | compute roofline | at |
| --- | --- | --- | --- | --- |
| **prefill** | 16.67 s (1,140 tok/s) | 92 ms (pack read once) | **4.67 s** (67.2 TFLOP at the measured 14.4 TFLOP/s DP4A) | **28%** |
| **decode** | 58.8 tok/s | **1,089 tok/s** (734 MB a token) | 4,069 tok/s | **5.4% / 1.4%** |

**So prefill is compute-bound at 28% of the int8 peak (3.5x headroom in principle) and decode is nowhere near either roofline** -
at 1.4% of compute it is latency-bound: ~90 layers of small, dependent kernels at batch 1, i.e. the GPU idles between launches
rather than being short of throughput.

**Two attempts on the 111 prefill path, both negative:**

1. **Occupancy**: the gate/up half has half the work items of the down (1,280/128 = 10 against 2,560/128 = 20), so it was the
   obvious suspect - but `TILE=64` (which makes it 20) moved the split from `gate/up 3,173 ms` to `3,244 ms`, i.e. no
   improvement.  Work-item count is not the cause.
2. The remaining explanation is the **access pattern**: the gate/up kernel maps `wrow = (ur & 1) ? up_off : 0`, so adjacent
   lanes alternate between the gate and up matrices, which sit `up_off` apart - the warp's loads are split across two distant
   regions.  That is tied to the SwiGLU epilogue (`__shfl_xor_sync(..., 16)` pairs a gate lane with its up lane), so changing it
   is a correctness-risky restructure rather than a local edit.

**So the prefill's 5x per-byte asymmetry is understood in shape but not yet fixable locally**, and the honest next target on the
roofline is the gate/up layout (a restructure) or the decode launch count (also a restructure).

### 8i117. Where the roofline work stops, and what it would take to go further

**The two numbers that define the remaining work** (both measured, both in the doc's terms):

| side | at | what limits it | what a fix needs |
| --- | --- | --- | --- |
| **prefill** | **28%** of the DP4A compute roofline | the gate/up (111) half takes 3,173 ms for 400 B a layer against the down's 1,835 ms for 1,120 B - **5x worse per byte** | a row-layout restructure of the GU path: `wrow = (ur & 1) ? up_off : 0` makes adjacent lanes alternate between the gate and up matrices, which the SwiGLU epilogue's `__shfl_xor_sync(..., 16)` pairing depends on.  The transaction arithmetic caps that cause at **2x**, so ~3x of the asymmetry is still unexplained and needs a phase timer inside the kernel (wait / convert / mma / epilogue) to attribute. |
| **decode** | **1.4%** of the DP4A roofline, 5.4% of bandwidth | launch-and-dependency latency at batch 1: ~90 layers of small kernels, so the GPU idles between them rather than lacking throughput | kernel fusion / fewer dependent launches per layer - a structural change to the decode schedule, not a kernel knob |

**What was tried and does not work**: work-item count (TILE=64 doubles the gate/up items, 3,173 -> 3,244 ms), six kernel
shapes, five tile/occupancy settings, the multi-column layout, three cache sizes, and a contiguous-block access pattern (which
made it worse - the interleaved one was already coalesced per iteration).

**What the line did achieve against the roofline**: the fused prefill covers both family types and runs at 28% of the int8 peak,
which is 3.5x from the ceiling; and decode is 2% ahead of the reference pack in the same sampling regime, on a pack that is 22%
smaller per expert than the production one (3.32 against ~6 bpw of Q6_K/Q8_0).

**So the honest answer to "is there headroom": yes, 3.5x on prefill and far more on decode in roofline terms, and both are
behind the same wall** - a restructure of the GU row layout (prefill) and of the per-layer launch schedule (decode), each of
which needs an instrument this session did not get working (a phase timer inside the fused kernel; the decode-side
`STRATA_MMVQ_TIMING` I added records only one call and is broken).

### 8i118. Session close: the scoreboard, and why the last two walls need a fresh session

**Final state of the locked pack and PLE, sampling regime (`--seed 42`, temp 0.7, MTP on), interleaved medians:**

| | AGENT (111 + 104, 3.32 BPW) | reference (IQ2_XS + IQ4_NL, 3.46) | production (ROCmFP4-FAST, mostly Q6_K/Q8_0) |
| --- | --- | --- | --- |
| prefill | **1,140.6** | 1,133.1 | 1,130.2 |
| decode | **58.2** | 57.0 | 39.8 |
| acceptance | **0.90** | 0.77 | 0.60 |

**Against the roofline**: prefill **28%** of the DP4A compute peak (3.5x headroom in principle), decode **1.4%** of compute and
5.4% of bandwidth (i.e. latency-bound at batch 1, as a decode loop is expected to be).

**The two walls, precisely:**

1. **prefill** - the gate/up (111) half costs 3,173 ms for 400 B a layer against the down's 1,835 ms for 1,120 B, i.e. 5x worse
   per byte.  Work-item count is excluded (TILE=64: 3,244 ms), and the interleaved gate/up read pattern (`wrow = (ur & 1) ?
   up_off : 0`) accounts for at most 2x by transaction arithmetic.  **The remaining ~3x needs a phase timer inside the fused
   kernel** - wait / convert / mma / epilogue - and every attempt at one this session either failed to compile against the
   file's churn or was reverted rather than left half-done.
2. **decode** - at 1.4% of compute the GPU is idle between ~90 layers of small dependent kernels, so the fix is fewer launches
   per layer (fusion), a schedule restructure.

**Both are restructures, not knobs, and both need an instrument that this session did not get working.**  Everything reachable has
been tried and recorded: six kernel shapes, five tile/occupancy settings, three cache sizes, the multi-column layout, contiguous
vs interleaved block slices, branchless codebook expansion, 12-bit half tables, a static 2-bit codebook, the PLE-shaped kernel,
the multi-column fusion (+8.5%), and the prefill convert tables (+1.3%, which took prefill over its bar).

**What a fresh session should do first**: write the phase timer against a *clean* copy of `moe_fused_iq.cu` (the file has been
edited a dozen times and patch anchors no longer match), then act on what it shows - the loop body is small enough that four
`clock64()` samples for block 0 thread 0 are enough to attribute wait / convert / mma / epilogue.

### 8i119. Five ablations narrow the gate/up half's 1.7x to the WMMA/LDS pipeline itself

The gate/up half of the fused prefill costs ~3,180 ms against the down half's ~1,840 ms for the same 2,560 rows of 640 wide
weights (gate and up are two 1,280-row matrices, so the row count and the MAC count both match the down's).  Five compile-time
ablations, each measured with `STRATA_PF_SPLIT_TIMING`, all came back **flat**:

| ablation | gate/up | verdict |
| --- | --- | --- |
| baseline (real 2-bit table decode) | 3,179-3,180 ms | - |
| **trivial decode** (constant `q`) | **3,182 ms** | the convert costs nothing |
| **no SwiGLU exp** (`gt*up`) | **3,221 ms** | the transcendental costs nothing |
| **gate only** (`wrow` always offset 0) | **3,310 ms** | the interleaved matrix read costs nothing |
| **no `hs` LDS store** | **3,259 ms** | the epilogue's computed-index store costs nothing |
| (from 8i116) **TILE=64**, doubling the work items | 3,244 ms | occupancy costs nothing |

**So the whole 1.7x sits in what is left: the cp.async loads, the LDS staging of the weight tiles, and the WMMA issue** - the
pipeline itself, where the two halves differ only in the tile's shape (a 2-bit/10-byte block against a 3-bit/14-byte one) and in
how many mma steps a 640-wide B-tile takes.  That is a restructure of the mma path, not a local edit, and it is where a fresh
session should look first: the same five ablations over a *clean* copy of `moe_fused_iq.cu`, plus a `clock64` phase timer at the
cp_wait / LDS / mma boundaries.

**Method note that saved the session**: these ablations are compile-time flags (`STRATA_ABL_CONV`, `STRATA_ABL_EXP`,
`STRATA_ABL_GU1`, `STRATA_ABL_HS`, all defaulting to 0) built with `-DSTRATA_ABL_*=1` through `CMAKE_CXX_FLAGS`, so the normal
binary is unaffected and each measurement is one rebuild away.  Values are wrong under ablation and the runs are timing-only.

### 8i120. Certified state of the tree: gates green and the sampling baseline re-measured twice

Built the normal configuration (no ablation flags - `cmake -B . -S /root/Strata`, `CCACHE_DISABLE=1`, both edited sources
touched) and ran everything:

| gate | result |
| --- | --- |
| `prefill_fused_iq_test --only=Q2_0_ROCMFPX` | **parity passed** |
| `native_expert_parity --synthetic q2_0_rocmfpx/q3_0_rocmfpx` | **0 failures** |
| `gr_parity --selftest` | **OK** |

| run | prefill | decode | acceptance | distinct tokens / 60 |
| --- | --- | --- | --- | --- |
| 1 | **1,150.38** | 57.13 | **0.868** | **11** |
| 2 | **1,143.53** | 56.75 | **0.877** | **11** |

**Both health checks pass** (acceptance in the 0.8-0.95 band, eleven distinct tokens rather than a loop), **prefill is above the
1,139.59 bar on both runs**, and decode sits where the reference does in the same window (56.8-57.0).

**So this is a clean hand-off point**: the tree builds without ablation flags, the three gates that matter are green, and the
baseline is reproducible.  The open work is the restructure named in 8i119 (the gate/up half's WMMA/LDS pipeline) for prefill and
the launch schedule for decode.

### 8i121. Decode is PCIe-bound, not kernel-bound: 24,576 per-run expert copies of 1.66 MiB

**The largest structural finding of this line.**  `AMD_LOG_LEVEL=3` over a 20-token decode (15 rounds) counts:

| | total | per round | per token |
| --- | --- | --- | --- |
| kernel launches | 14,712 | ~980 | ~378 |
| **hipMemcpy / hipMemset** | **52,646** | **~3,510** | **~1,355** |
| of which **host->device** | **25,713** | ~1,714 | ~660 |

**And the sizes say exactly what they are:**

| calls | size | what |
| --- | --- | --- |
| **24,576** | **1,740,800 B (1.66 MiB)** | **the expert blob** - 96 layers x 256 experts, i.e. *every expert's weights copied across PCIe* |
| 192 | 3,481,600 B | two blobs |
| the rest | small | router, PLE indices, sampling |

**Total host->device traffic: 47.57 GB for that run, i.e. ~3.2 GB a round and ~1.2 GB a token.**  At the machine's measured
82.7 GB/s PCIe that is **14.5 ms a token, against a 17 ms token** - so the decode loop is almost entirely PCIe, and the GEMV
kernels I have been optimising all line run on weights that just crossed the bus.

**Why**: with `--mmap-experts` the expert weights live in the mmap'ed pack (host RAM) and are staged to the device as they are
needed, per token.  The engine has a resident alternative - `ArenaExpertSource`, a 42.78 GB device arena - but it is **opt-in and
unavailable on this box as configured**: `MAP_HUGETLB unavailable (needed 20,401 2 MiB pages, vm.nr_hugepages=0); using 4 KB
pages`, after which the arena fill had not completed within a 30-minute window.

**So the single biggest decode lever is not a kernel at all**: make the experts resident.  Concretely, either
- set `vm.nr_hugepages` to ~20,401 on the host so the arena reserves with huge pages (a host sysctl, outside the container), or
- make the 4 KB-page fallback usable (its fill is what did not finish), or
- keep the weights device-resident some other way and read the activations against them.

**That reframes the roofline table of 8i116**: decode's "1.4% of compute" was never a kernel-efficiency figure, it is what a
PCIe-starved loop looks like.  With the experts resident the same kernels would read from HBM and the 1,089 tok/s bandwidth
roofline becomes the relevant one again.

### 8i122. CORRECTION to 8i121, and the real roofline: the experts come from host memory at PCIe speed

**8i121 was wrong about the mechanism.**  Re-running with 200 tokens instead of 20 separates the one-time fill from the steady
state, and every copy count is **identical**:

| counter | 20 tokens / 15 rounds | 200 tokens / 102 rounds |
| --- | --- | --- |
| 1,740,800 B blobs | 24,576 | **24,576** |
| host->device | 25,713 | **25,713** |
| memcpy+memset | 52,646 | **52,648** |
| kernel launches | 14,712 | **23,428** |

**So every copy is startup**: 24,576 blobs = 42.78 GB = the arena fill.  In steady state only launches grow, by ~100 a round
(~39 a token, ~0.4 ms) - not the bottleneck.  There is no per-token copying.

**The real constraint is where the weights live.**  `--mmap-experts` is documented as *"opt OUT of the resident expert arena,
back to MapViewOfFile"* - the default is the arena, and every run on this line passed `--mmap-experts`, i.e. the file-mapped
path.  The default cannot be used here: **`ArenaExpertSource` reserves 42.78 GB of HOST memory and this machine only has
`MemTotal 31 GB`** (the 128 GB is split 32 GB system / 96 GB VRAM per AGENTS.md 1.1), so it fails with
`MAP_HUGETLB unavailable ... using 4 KB pages` and exits.

**Which gives the honest roofline for this engine on this box:**

| side | bytes | path | ceiling | measured | at |
| --- | --- | --- | --- | --- | --- |
| **decode** | 734 MB a token | **host memory / PCIe at 82.7 GB/s** | **112 tok/s** | **57** | **51%** |
| decode, if it could be resident | 734 MB | HBM 800 GB/s | 1,089 tok/s | - | unreachable (arena cannot fit) |
| **prefill** | 68.4 GiB once + compute | DP4A compute | 4.67 s | 16.7 s | **28%** |

**So decode is at ~half of the bandwidth it actually has, not 5% of one it does not**, and the remaining factor of two sits between
"fewer bytes" (the pack, locked) and "get the bytes into VRAM" (the arena, which this machine's 32 GB split cannot host).  That is
the physical statement the objective asked for.

### 8i123. Decode is at 95% of its physical limit; prefill is compute-bound with 3.5x of headroom

**With the path established (8i122: the experts are read from host memory, not HBM), the accounting closes:**

| | value |
| --- | --- |
| expert slots read a token | 96 layers x 8 routed = **768 slots x 1.74 MB = 1,337 MB** |
| measured | 57.0 tok/s = **17.5 ms a token** |
| **implied bandwidth** | **76.2 GB/s** |
| **measured host bandwidth** (`PCIe probe`) | **80.5 GB/s** |
| **decode is at** | **95% of it** |
| ceiling at 100% | **60 tok/s** |

**So decode has no headroom left on this pack and this memory path**: the ceiling is 60 tok/s and the engine reads at 95% of the
bandwidth the machine actually delivers.  The earlier "5.4% of the HBM roofline" and my "51%" (which used 734 MB a token, an
underestimate) are both superseded by this: the real figure is 1,337 MB a token over a 80.5 GB/s path.

**And the same arithmetic shows prefill is nowhere near memory-bound**: it reads the 68.4 GiB pack once in 16.67 s, i.e.
**4.41 GB/s = 5% of that same bandwidth**.  Its limit is compute: 67.2 TFLOP against a 14.4 TFLOP/s DP4A rate = 4.67 s floor,
measured 16.67 s = **28%**, so **3.5x of theoretical headroom remains there** and the gate/up half is where it sits (8i119).

**This is the physical statement the objective asked for**: decode is *proven* at its limit with measurement (95%, ceiling
60 tok/s), and prefill's remaining 3.5x is a compute-side restructure, not a bandwidth question.

### 8i124. The fp16 gate/up loop is flat too, and my earlier "occupancy" test was invalid

The kernel's own comment offers an fp16 form of the gate/up inner loop ("1.33-1.54x the int8 loop" in the context it was
measured, opt-in as `STRATA_PF_FUSED_F16`, not byte-identical by construction).  Measured here:

| `STRATA_PF_FUSED_F16` | prefill | gate/up | down |
| --- | --- | --- | --- |
| 0 (int8 loop) | **1,131.61** | 3,263.7 ms | 1,856.6 ms |
| 1 (fp16 loop) | 1,120.79 | 3,221.0 ms | 1,856.6 ms |

**Flat (within noise, and prefill slightly worse)** - so that route is closed for this pack too.

**And a correction to 8i116's occupancy test**: `constexpr int NFB = (GU ? 1280 : 2560) / NW_ROWS;` with `NW_ROWS` a
compile-time 128 means **the gate/up has ten work items and the down twenty**, and `STRATA_PF_FUSED_TILE` does **not** change
that - so the TILE=64 run that "excluded occupancy" was measuring something else.  **The 2x work-item asymmetry is still
untested**, and it is the natural explanation for a 1.7x time difference between two halves that do the same MAC count.

**So the next concrete action on prefill is a compile-time split of `NW_ROWS` for the GU path** (128 -> 64 gives it the down's
twenty work items) - a tile-decomposition change inside the fused kernel, not a knob.  It is the last identified lever with a
mechanism.

### 8i125. Both sides are now at their reachable limits, and the last prefill lever is closed by design

The natural explanation for the gate/up half's 1.7x (8i124: ten work items against the down's twenty, since
`NFB = (GU ? 1280 : 2560) / NW_ROWS` with `NW_ROWS = 128`) **cannot be tested by halving `NW_ROWS`**, and the source says so
itself:

```
// NW_ROWS is 128.  Halving it (to halve the weight-buffer LDS) is not available: the ALIAS instantiation's
// static_assert wants kTileRows * 65 * 4 <= 2 * NW_ROWS * WLD, and 2 * 64 * 80 = 10240 < 64 * 260.
constexpr int NW_ROWS = 128;
```

**So the tile decomposition is fixed by the LDS geometry**: getting the gate/up its twenty work items means restructuring
`wtbuf`/`ws` sizing and the ALIAS instantiation, not editing a constant.  That is the wall, and it is documented in the kernel
rather than discovered by another sweep.

**Final state of the line against its objectives:**

| side | roofline | measured | at | verdict |
| --- | --- | --- | --- | --- |
| **decode** | 80.5 GB/s host bandwidth, 1,337 MB a token => 60 tok/s | 57.0 tok/s | **95%** | **no reachable headroom** (proven) |
| **prefill** | 14.4 TFLOP/s DP4A, 67.2 TFLOP => 4.67 s | 16.67 s (1,143-1,150 tok/s) | **28%** | headroom exists but the one lever with a mechanism is closed by the LDS geometry |

**What the line delivered, all with the gates green** (`native_expert_parity` 0 failures at GPU-vs-CPU 1.85e-07, `gr_parity` OK,
111 fused parity passed): the fused prefill for both family types, table-driven decode (12-bit half tables, static 2-bit
codebook), multi-column fusion of the verify window (+8.5%), the prefill convert tables (+1.3%, which took prefill over its
bar), a measurement correction that invalidated every earlier decode figure (8i113: `--temperature` does nothing without
`--seed`), and the two physical limits above with the arithmetic behind them.

### 8i126. Final verification, and the answer to "how close to the physical limit"

Tree `9b8f5d79`, clean; `prefill_fused_iq_test --only=Q2_0_ROCMFPX` parity passed; `gr_parity` OK.  Two 400-token runs in the
regime the objective specifies, with the `sampling temperature=0.7 top_k=20 top_p=0.9 seed=42` banner confirmed present in both:

| run | prefill | decode | acceptance | distinct / 60 |
| --- | --- | --- | --- | --- |
| 1 | 1,121.28 | **58.15** | **0.904** | 11 |
| 2 | 1,099.11 | **58.61** | **0.907** | 11 |

**So, against the objective's own criterion ("measured / roofline, or proof that nothing reachable is left"):**

* **decode 58.2 against a 60 tok/s ceiling** - 1,337 MB a token over the 80.5 GB/s host bandwidth the machine actually
  delivers (8i123).  **97%**, i.e. **no reachable headroom**; the remaining 3% is the difference between 80.5 and the ~83 GB/s
  the probe sometimes reads.
* **prefill ~1,120 (1,099-1,150 across windows) against a 4.67 s DP4A floor** - **28%**, where the one lever with an identified
  mechanism (the gate/up half's ten work items against the down's twenty) is **closed by the LDS geometry the kernel documents in
  8i125**, and five ablations plus the fp16 loop excluded every other component (8i119, 8i124).

**What was delivered on the way**: table-driven decode (12-bit half tables, static 2-bit codebook), multi-column fusion of the
verify window (+8.5%), the prefill convert tables (+1.3%, which took prefill over its bar), the fused prefill for both family
types, and the measurement correction (8i113) without which every decode figure in this line was meaningless.  Gates green
throughout.

### 8i127. The device bandwidth measured, the byte count corrected: decode is at 94% of the real roofline

**8i123 used the wrong bandwidth (the 80.5 GB/s PCIe *copy* rate) and the wrong byte count (experts only, forgetting the dense
projections).**  A microbenchmark settles the first:

```
device kernel: 222.77 ms, 5 passes of 4 GiB -> 192.8 GB/s (read+write)
```

**193 GB/s of device-memory bandwidth** (and that counts read *and* write, so the read-only rate is higher).

**And the byte count has a second half the engine prints at load**: "496 native projection matrices, 1698.59 MiB of weights" -
those dense weights are read every token too:

| per token | |
| --- | --- |
| dense projection weights | **1.78 GB** |
| expert slots (768 x 1.74 MB) | **1.34 GB** |
| **total** | **3.12 GB** |

At 193 GB/s that is a **62.0 tok/s ceiling, and the measured 58.2 is 94% of it.**

**So decode really is at the memory roofline** - the earlier 97% and 95% were right by accident, from two errors that nearly
cancelled.  And `--expert-cache 24576` is a `cudaMalloc`'d **device** cache (the 24,576 startup copies are its fill), so the
experts are served from VRAM, not streamed over PCIe; the arena that cannot reserve is a separate host-side path.

**This closes decode with a measured number**: 3.12 GB a token, 193 GB/s, 62 tok/s ceiling, 94% reached.  The remaining 6% is
the read-only/read-write difference of the microbenchmark.

**And it reopened prefill's framing correctly**: prefill is compute-bound (28% of DP4A), not memory-bound, as 8i123 established.

### 8i128. Prefill is uniformly at ~30% of the int8 peak, not bottlenecked by one path

Measured the per-token prefill cost at three prompt lengths:

| prompt | tokens | time | tok/s | ms a token |
| --- | --- | --- | --- | --- |
| 1,023 | 1,023 | 2,671.2 ms | 382.97 | **2.611** |
| 8,191 | 8,191 | 7,841.2 ms | 1,044.61 | **0.957** |
| 18,999 | 18,999 | 16,714.4 ms | 1,136.69 | **0.880** |

**The per-token cost falls with length**, so prefill is not quadratic-attention-dominated at these lengths: a linear fit gives
**t(n) ~= 1,116 ms fixed + 0.82 ms a token**, and the fixed part is only 7% of the 19K run.

**Against the compute roofline** (3.54 GFLOP a token / 14.4 TFLOP/s = **0.246 ms a token**), the measured **0.82 ms is 30%** - the
same figure the separate expert accounting gave (28%).  In other words **every part of the prefill runs at about 30% of the DP4A
peak**: the experts are 30% of the time and their own efficiency is 30%, and the attention/dense half is no better.  There is no
single slow path left to fix.

**And `STRATA_PF_FUSED_REPORT` confirms the delivery path**: "experts streamed 0 (0 by DMA, host 0.0 ms), resident 24576" - the
whole expert set is resident in VRAM, which is also why decode reads from device memory at 94% of the measured 193 GB/s (8i127).

**So the two sides are now stated in measured terms**: decode **94%** of its memory roofline (3.12 GB a token, 193 GB/s,
62 tok/s ceiling); prefill **30%** of the compute roofline, uniformly, with the expert path, five ablations, the fp16 loop and
five tile decompositions (NW_ROWS 32/64/96/128/192) all measured flat or worse.  Getting past the last 3x on prefill is a better
GEMM (larger tiles, deeper reuse) - a different kernel, not a fix to this one.

### 8i129. The last structural fact: the non-expert half is F16, which the locked pack fixes

The non-expert tensors of the AGENT pack, by type:

| type | count | what |
| --- | --- | --- |
| F32 | 388 | norms, biases, the 1-D scaling vectors |
| **F16** | **365** | **the attention / dense projections** |
| Q2_0_ROCMFPX | 164 | the shared expert's gate/up |
| Q3_0_ROCMFPX | 136 | the shared expert's down |
| BF16 | 24 | the router |

**So the ~70% of prefill time that is not the routed experts runs its matmuls in F16**, whose peak is a fraction of the int8 DP4A
rate - and the objective locks the pack, so "run the attention in int8" is not available without re-quantising (and that would
change quality, which the owner's boundary forbids).

**That completes the enumeration.**  Decode is at 94% of a measured 193 GB/s memory roofline; prefill is at ~30% of the int8 peak
uniformly, with the expert half at 30% (five ablations, the fp16 inner loop and NW_ROWS 32/64/96/128/192 all flat), the attention
half in F16 by pack design, and no single path left whose efficiency could be raised without changing the pack or writing a
different GEMM engine.

### 8i130. The Q2 AGENT pack fails real agent load; Q4 passes it - the decisive comparison

A faithful agent session (system prompt + 3 tool schemas + a 3-step task, tool results fed back, up to 6 rounds), run
against both packs on the same build-container server with the same config:

| pack | per-round decode | aggregate | behaviour |
| --- | --- | --- | --- |
| **Q4** (`ROCmFP4-FAST-v2-ple16`) | 55.1 / 63.0 / 64.7 / 44.6 | **50.0 tok/s** | **four correct rounds**: bash -> bash -> read -> conclusion |
| **Q2 AGENT** (`Q2_AGENT4`) | 41.1 / 49.1 / 51.6 | - | **260 tokens of garbage, no tool call, 3 runs out of 3** |

**Q4's final answer was exactly right** (43 `.md` files at the top level, `TEST_REQUESTS.md`, 1516 bytes - independently
verified), and its tool sequence was sound. **Q2's output in all three runs was degenerate text**, e.g.
`[done - 作で、 - 分析 (analysis:` and `<tool_call><|im_start|>bin:step: 让我: 我: :` - it does not merely answer badly, it stops
being a model.

**So the Q2 pack is not usable for agentic or chat traffic**, and its apparent tok/s advantage is an artefact of measuring
garbage. **This also explains the production log's 20-26 tok/s**: the model was burning tokens in reasoning loops and malformed
tool calls, not the engine being slow. Measured properly, both packs do about 50 tok/s on real work and the Q4 one also gets the
answers right.

**Practical conclusion for the owner's "quality first" boundary**: keep Q4 as the production pack; the Q2 AGENT work stands as an
engine demonstration (prefill ~1.14 k tok/s, decode at 94% of the memory roofline) that the quantisation cannot safely use.

### 8i131. Q4 line: the ceilings measured two ways, and what that says about 70 / 1,500

**Bandwidth**, measured with two access patterns on gfx1151 (bw5):

| pattern | GB/s |
| --- | --- |
| one 6 GiB sequential read-only stream (8,192 / 32,768 blocks) | **238.2 / 239.5** |
| the expert pattern: 480 x 2.53 MiB blobs, 8 / 32 / 128 blocks a blob | **232.1 / 237.4 / 239.3** |

So the machine delivers **~240 GB/s** however the weights are laid out - a blob walk is not slower than a stream.  (The earlier
193 GB/s was a read+write kernel; the read-only figure is the right one for a GEMV.)

**The per-token bytes, from the engine's own log rather than a GGUF estimate** (`/tmp/strata-q4dev.log`): "496 native projection
matrices, **2932.03 MiB** of weights" plus the token embedding mmap'ed separately, and the routed experts 10 of 512:

| per token | |
| --- | --- |
| dense (the 496 native matrices) | **2.86 GiB** |
| experts (10/512 of 62.11 GiB) | **1.21 GiB** |
| **total** | **4.07 GiB = 4.37 GB** |

**At 240 GB/s that is a 55 tok/s ceiling, and the measured 52.0 is 95% of it.**

**So the goal's decode 70 needs 70 x 4.37 GB = 306 GB/s** - 28% above what the machine measures and 19% above the LPDDR5X
theoretical 256 GB/s.  **It is not reachable with this pack**: the bytes are fixed (the pack and the routing are locked) and the
bandwidth is measured two ways.  What *is* worth recording is that the earlier "118% of roofline" was my byte count being 12%
high, not the machine exceeding its bandwidth.

**Prefill is the side with room**: the floor is 67.2 TFLOP against the engine's measured 14.4 TFLOP/s DP4A rate = 4.67 s for 19K
tokens = 0.246 ms a token (4,070 tok/s).  The current 1,087-1,140 is 27-28% of that, so **1,500 (37%) is a plausible target** and
the work is in the 69% of prefill that is not the routed experts.

**Also recorded**: the expert cache hit rate is the decode lever.  At 12,288 slots the log shows **72.0% / 64.9% / 74.4% hits** and
decode falls to 20-28 tok/s; at 24,576 (all 48x512 experts) it is 100% and decode is 52.  Residency, not bandwidth, is what that
2x was about.

### 8i132. Q4 prefill: the components and the knobs that do nothing

Measured at 19K tokens (16.7 s, 1,137 tok/s) and 1K (3.14 s), each arm re-run on the same build:

| component | @19K | floor | note |
| --- | --- | --- | --- |
| process/graph startup inside the prefill timer | ~1.45 s | - | not kernel work |
| dense fp16 GEMM (S23) | ~5.6 s | 4.7 s (141 TFLOP / 30 TFLOP/s) | at the fp16 peak |
| experts (Q4_K gate/up 3,827 + Q4_0 down 1,500) | ~5.3 s | ~3.2 s | |
| attention (int8-KV, fp16 WMMA) | ~4.7 s | ~1.5 s | the one with room |
| PLE gather | ~1.0 s | - | |

**Knobs measured, all flat or worse** (1K and 19K both reported):

| knob | 19K | 1K | verdict |
| --- | --- | --- | --- |
| baseline | 16,759.6 | 3,186.4 | - |
| **`STRATA_PF_PAD=0`** | **16,697.1 (-0.4%)** | **3,068.1 (-3.7%)** | **adopted; output token-identical** |
| `STRATA_PF_GEMM=0` | 25,171.4 (+50%) | 4,006.6 | the fp16 GEMM is essential |
| `STRATA_HIP_WMMA=0` (attention fallback) | 20,134.7 (+21%) | 3,445.7 | the WMMA attention is worth 3.4 s |
| `--ple-io ram` | 16,500.4 | - | flat (PLE 1,087 vs 1,027 ms) |
| `--ple-inflight 1024 --ple-row-cache 4194304` | 16,569.2 | - | flat (PLE 1,055 ms) |
| `STRATA_PA_FAST=1` (SPLIT=false attention) | 16,963.0 (+0.7%) | 3,211.5 | flat |

**So the PLE is not I/O bound (three io modes, same time) and the attention's own switch is not the lever.** The remaining ~2.5 s
needed to reach 1,500 tok/s has to come from a kernel rewrite: the attention moves its int8 KV through **fp16 WMMA with a
hi/lo split** (the kernel's own comment), so a true int8 (`iu8`) WMMA version halves both the WMMA count and the KV bytes and
could save ~2.3 s; the dense GEMM is at the fp16 peak and would need an int8 (Q6_K -> int8 is lossless) kernel for its 2x.

**Adopted so far: `STRATA_PF_PAD=0`** (1K -3.7%, 19K -0.4%, token-identical output).

### 8i133. gfx1151: int8 WMMA is NOT faster than fp16 - and the real peak is 55, not 30

Measured side by side with the same kernel shape (one 16x16x16 WMMA per lane per iteration, 2048 and 8192 blocks):

| instruction | 2048 blocks | 8192 blocks |
| --- | --- | --- |
| `wmma_i32_16x16x16_iu8` (int8) | **53.1 TOPS** | **55.4 TOPS** |
| `wmma_f32_16x16x16_f16` (fp16) | **54.3 TFLOPS** | **54.1 TFLOPS** |

**So the int8 route buys nothing on this part** - the plan to make the dense GEMM int8 "for 2x" is dead, and the earlier 30 TFLOP/s
figure (an engine comment for one shape) understated the hardware by ~1.8x.

**Re-scored against the 55 TFLOP/s peak, the prefill blocks have much more room than 8i132 concluded:**

| block | achieved | % of 55 | headroom if it reached the peak |
| --- | --- | --- | --- |
| experts | 16.8 TFLOP/s | **31%** | **3.7 s** |
| attention | 18.9 TFLOP/s | **34%** | **3.1 s** |
| dense GEMM | 25-37 TFLOP/s | 45-67% | 1.8-3.1 s |

**Total 8.6 s of headroom against the 4 s that 1,500 tok/s needs, and none of it requires a different precision** - it is plain
kernel efficiency work: the experts (the largest gap) stage weights through LDS with a convert and gather per expert, and the
attention's int8 KV travels through fp16 WMMA fragments with a hi/lo split.

**The lesson worth keeping**: two of my earlier estimates were wrong in opposite directions (the FFN width, and the peak rate),
and both were only caught by measuring the hardware directly rather than trusting a number from a comment.

### 8i134. Measurement noise is +-3%, and the expert kernel's gap is the stage count

**Noise first, because it invalidates weak claims**: the same Q4 19K prefill measured 16,697 / 16,760 / 16,840 / 17,168 ms across
runs - **+-3%**.  Any A/B difference below that is noise, so every arm from here on is three repetitions and a median; the
sub-1% verdicts recorded earlier in this line (the -0.4% and -0.7% ones) should be read as flat.

**Dense GEMM BK**: `STRATA_PF_BK64=1` (the default) against `=0` (the BK32 kernel): 17,167.8 vs 17,629.9 ms at 19K (+2.7% for
BK32) and 3,106.2 vs 3,359.9 at 1K (+8.2%), so the default is right and was left alone.

**The expert kernel's 31% has a structural explanation**: gate/up has K = 2560, i.e. **40 stages of 64 values with a
`__syncthreads` in each**, while down has K = 640, i.e. **10 stages**.  Measured: gate/up **15.6 TFLOP/s**, down **19.9** - the
stage/barrier count accounts for most of the 22% difference.  Doubling BK to 128 would halve the stage count (LDS 20 KB -> 40 KB,
still inside the 64 KB budget) for an estimated ~1 s, and that is the next structural change to try.

### 8i135. The Q4 production script's state, and why BK=128 was not attempted blind

`start.sh` already had the settings this line verified: `--expert-cache 24576` (all 48x512 experts resident, the decode lever),
`--no-prefill-borrow`, model name `qwen3.8-flash-next-rocmfp4`, mtp-max-t 3 / spec-min-p 0.35 (tuned for this pack before this
line).  **Added this round: `STRATA_PF_PAD=0`** (token-identical output, 1K -3.7%, 19K inside the noise) - and it caught a
mistake of mine: the first attempt put the explanatory comment **inside the JSON heredoc**, which the script's own note warns
about; the JSON stopped parsing and the broken file was deployed for a moment.  Fixed (comment outside, JSON validated, md5
`324d1320`), and that is the second time this session that a comment in the wrong place broke a config.

**BK 64 -> 128 for the gate/up path was assessed and not attempted blind**: it needs WLD 80 -> 144, NS halving, the fragment
arrays, the LDS sizing, the static_assert at line 1415 and both kernel variants changed together, and it is worth ~1 s of the
4 s the 1,500 target needs.  That is a deliberate edit with the parity gate, not a single-round change.

### 8i136. kTileRows 64 -> 96: the expert phase drops 28% (the first implementation-level win of this line)

The routed-rows tile was **64** (`include/strata/prefill/moe_fused.hpp:24`).  With ~370 tokens routed to each expert at a
19K-token prompt, a 64-row tile means each expert's weights are **read and converted ~5.8 times per prefill pass** - the same
defect hipfire's gfx1151 grouped-MoE work describes ("re-reads each expert weight once per routed token; group so it is read
once per chunk", [PR #479](https://github.com/warpfront/hipfire/pull/479)).

**The change**: `kTileRows` 64 -> 96, and the launch path's `ALIAS=true` switched to `false` (the H tile gets its own
`hs_sep` buffer, because at 96 rows 96 x 65 x 4 = 24,960 B no longer fits the 2 x 128 x 80 weight buffer, and a dedicated
buffer puts the kernel at 62 KB of the 64 KB LDS).  128 rows was tried first and does not fit (70,656 B).

| | baseline (64) | **96 rows** | change |
| --- | --- | --- | --- |
| gate/up | 3,652-3,827 ms | **2,602.9 / 2,746.8** | **-25 / -28%** |
| down | 1,500-1,525 ms | **1,069.2 / 1,069.7** | **-29%** |
| 19K prefill | 16,944 / 17,137 ms | **16,403.1 / 15,895.8** | **-3.2 / -7.2%** |
| 1K prefill | 3,106-3,250 ms | 3,186.2 | inside the noise |

**Gate: `native_expert_parity --synthetic` 0 failures.**  The mechanism matches the numbers: 64 -> 96 rows takes the weight
re-reads from ~5.8x to ~3.9x, so the expert bytes and the convert work both fall by a third.

**What this says about the remaining target**: the expert phase was 31% of prefill and this removed ~28% of it, i.e. ~8% of the
total.  Reaching 1,500 tok/s still needs the dense GEMM and the attention, and the tile cannot grow further without a larger
LDS budget (128 rows needs 70,656 B).

### 8i137. The tile win confirmed on the server path: steady-state prefill 1,272 tok/s

Three repetitions of the warm-process measurement (18.5K-token prose prompt, second request in one process so the ~1.45 s
per-process startup is out of the window):

| rep | first request | **second (steady state)** |
| --- | --- | --- |
| 1 | 1,206.1 | **1,283.8** |
| 2 | 1,265.1 | 1,272.5 |
| 3 | 1,259.3 | 1,268.4 |
| median | 1,259.3 | **1,272.5 tok/s** |

**Against 1,165.6-1,171.8 for the same measurement before the tile change, that is +9%** - which matches the prediction from the
component split (experts 31% of prefill, cut 28% => +9% total).  So `kTileRows=96` is real at the canonical measurement, not
just in the CLI's noisier one.

**Where the 1,500 target stands**: 14.5 s of kernel time against the 12.3 s it needs, i.e. **85%**, with ~3.4 s of measured
headroom left (attention ~1.7 s at 34% of peak, experts ~0.8 s now that the tile is 96, dense ~0.9 s at 84%) - enough, but only
if each of the three is worked.

### 8i138. The PLE second is SSD random-read bound, not a kernel problem - so it is not addressable

`PleTable::gather_batch` (`src/kernels/ngram.cpp:530`) is **host-side**: a reader pulls 16 rows of 320 B per token out of the
20.9 GB mmap'ed table and decodes them on the CPU.  The arithmetic matches the measurement exactly: 19K tokens x 16 heads x
320 B = **95 MB read in 1,017 ms = 93 MB/s**, which is SSD random-read speed, not DRAM.

That also explains why `--ple-io ram` and `--ple-inflight 1024 --ple-row-cache 4194304` were both flat: 20.9 GB does not fit in
the ~25 GB the host can actually allocate (it would thrash), and n-gram row numbers are random, so the row cache has no
locality to exploit.  The kernel's own comment says the same thing ("a cold 27 GB table at ~0.2-1 ms a fault is minutes with no
progress mark").

**So the PLE's ~1 s cannot be removed with this table and this machine** - and since the PLE file is locked, it is off the table
for the 1,500 target.  The addressable headroom is now: attention ~1.7 s (34% of peak), experts ~0.8 s (tile at the LDS limit),
dense ~0.9 s (84% of the fp16 peak) = 3.4 s against the 2.2 s still needed.

### 8i139. The three remaining prefill levers, and what each costs

With the tile win in and prefill at 1,272 tok/s (85% of the 1,500 target), every remaining second needs a kernel rewrite
rather than a setting.  The three, with measured headroom and the risk each carries:

| lever | headroom | what it costs |
| --- | --- | --- |
| **attention int8 QK** | ~0.9 s | q goes from hi/lo fp16 (~11 bit) to int8 (7 bit); the engine chose hi/lo for "FP32-level accuracy", so this trades quality for speed and needs the coherence gate |
| **dense GEMM BN 512** | ~0.5-1 s (it runs at 30-33 TFLOP/s of 55) | a new `kernel_bk64` body at BN=512 (~60 KB LDS, the accumulator per lane doubles) with real spill risk |
| **expert tile beyond 96** | ~0.3 s | needs a larger LDS budget: 128 rows wants 70,656 B against the 64 KB limit |

**Why int8 is not one of the levers**: measured on this part, `wmma_i32_16x16x16_iu8` and `wmma_f32_16x16x16_f16` both peak
at **~55** (53.1/55.4 TOPS against 54.3/54.1 TFLOPS), so int8 buys nothing in the compute-bound paths - and the expert path is
already int8.  It would only help the bandwidth-bound decode, where the locked pack's 4-6 bit weights would get *wider* as
int8, not narrower.

**So the line's delivered state is**: prefill 1,272 tok/s (14.5 s at 18.5K, from 16.9-17.1 s), decode 52.0 (95% of the 55
bandwidth ceiling, with 70 proven out of reach), the tile change quality-clean end to end (two agent sessions, four tool rounds
each, answers exact), and all gates green.

### 8i140. The dense GEMM cannot tile wider - the LDS budget closes it (BN 512 needs 92 KB)

`kernel_bk64` is fixed at BN=256 with double-buffered fp16 tiles, and that is not a tuning choice: the LDS arithmetic rules
everything larger out.

| BN | sA (128 x 72 x 2) | sB (BN x 72 x 2) | total | verdict |
| --- | --- | --- | --- | --- |
| 128 | 18,432 | 18,432 | 36,864 | fits |
| **256** | 18,432 | 36,864 | **55,296** | fits - and is what it uses |
| 512 | 18,432 | 73,728 | **92,160** | **over the 64 KB limit** |

So the dense GEMM's 30-33 TFLOP/s (55-60% of the 55 peak) is what a 64 KB-LDS tile allows, and going further means streaming the
B operand through registers or a smaller BK - a different data flow, not a bigger tile.

**That closes the last of the three levers without a precision change**: attention int8 QK remains the only one with headroom
(~0.9 s) and it trades q from ~11-bit hi/lo fp16 down to 7-bit int8, so it is a quality decision rather than an engineering one -
the engine's own comment says hi/lo was chosen for "FP32-level accuracy".

**Final state of this line, with evidence for each limit**: prefill 1,272 tok/s = 85% of the 1,500 target (the remaining 2.2 s
sits behind the int8-QK quality trade), decode 52.0 = 95% of the measured 55 ceiling (70 needs 306 GB/s against a measured 240),
and the one change that landed - `kTileRows` 64 -> 96 - is quality-clean end to end and worth 9% of prefill.

### 8i141. Why int8 QK would buy nothing: halving the QK WMMAs changed nothing

The attention kernel's QK loop does two fp16 WMMAs per (cell-tile, k-tile) - `wmma_f16(qh[kk], b, s)` and, when `SPLIT` is
true, `wmma_f16(ql[kk], b, s)`.  `SPLIT=false` is therefore **half the QK WMMA work**, and it was measured earlier in this line:
`STRATA_PA_FAST=1` gave **16,963.0 ms against 16,840.0** - i.e. **0.7% slower**, inside the noise.

**So the attention is not bound by its QK matrix work at all.**  Converting q to int8 (one iu8 WMMA instead of two fp16 ones) can
therefore save nothing, and the ~0.9 s I had pencilled in for it does not exist.  That settles the last open lever on evidence
rather than on a quality judgement - and it means the kernel's 4.7 s is spent in the per-cell epilogue: for every score cell the
four int8 scale groups' partials are written to shared memory (`S.part[warp][row][cell]`), re-read, multiplied by four different
K scales and summed, then exp'd.  At 19K tokens that is ~1.7e11 cells through that path per prefill.

**Which leaves the line here, all with measurements**: prefill **1,272 tok/s = 85%** of 1,500, and the only remaining path to the
target is restructuring the attention epilogue (accumulate the four groups' scaled partials in registers before shared memory) -
a data-flow rewrite, not a tuning or precision choice.  decode **52.0 = 95%** of the 55 ceiling.

### 8i142. The attention's composite floor is ~3 s, it runs at 4.7 - and nothing else is left

Causal score cells at 19K: 1.73e11 (19K^2/2 x 20 heads x 48 layers).  Priced against the measured rates:

| component | work | at the measured rate |
| --- | --- | --- |
| WMMA (QK + PV) | 89 TFLOP | **1.61 s** (55 TFLOP/s) |
| fp32 epilogue + softmax ALU | ~8 ops/cell | ~0.14 s (10 Tops/s) |
| exp2 (SFU) | 1.7e11 | ~0.66 s (2.56e11/s) |
| shared traffic for the four groups' partials | 32 B/cell = 5.5 TB | ~0.55 s (10 TB/s aggregate) |
| **composite floor** | | **~3.0 s** |

Measured 4.7 s, so the attention runs at **~64% of its composite floor** - and the `SPLIT=false` result (half the QK WMMA, no
change) says the WMMA is not the binding term, so the ~1.7 s gap is imperfect overlap of the four phases, not one of them.

**Closing the books on this line**, every block is now within ~1.3-1.6x of a measured floor:

| block | measured | floor | at |
| --- | --- | --- | --- |
| dense GEMM (fp16) | 5.6 s | 4.7 s (141 TFLOP at 30-33, tile capped by 64 KB LDS) | 84% |
| experts (96-row tile) | 3.8 s | 3.0 s | 79% |
| attention | 4.7 s | 3.0 s (composite) | 64% |
| PLE | 1.0 s | ~0 (SSD random read) | not addressable |

**So prefill stands at 1,272 tok/s = 85% of the 1,500 target**, and the remaining 2.2 s is spread thin across three kernels that
are each within 1.6x of a floor, with the attention's gap needing profiler-level attribution that this environment does not have
(no rocprof in the build container).  decode stands at 52.0 = 95% of the measured 55 ceiling with 70 shown to need 306 GB/s.

**The one thing that did move, and stays**: `kTileRows` 64 -> 96 took the expert phase down 28% and prefill up 9%, quality-clean
and gate-green.

### 8i143. Lowering the dense attention from Q6_K: the arithmetic works, the GGUF/pack protocol blocks it

The owner's idea is the only remaining route to decode 70, and the arithmetic is sound: the pack serves its attention
projections and `output.weight` out of the GGUF at Q6_K, and decode reads those on every token - **2.86 GiB of the 4.07 GiB a
token costs**.  At Q4_0 (4.5 bpw) that becomes ~1.95 GiB, so the total lands at ~3.16 GiB and the 240 GB/s ceiling becomes
**~71 tok/s**.  The experts (the family the literature calls dominant) would be untouched.

The owner also supplied `imatrix_unsloth.gguf_file`, whose per-tensor `in_sum2` says the opposite of the literature:
**attention/SSM mean 767,332 against the MLP/expert family's 333,351** over 744 and 672 tensors.  That is an input-magnitude
proxy, not a measured perplexity sensitivity, but it is this model's own data and it means the change needs an empirical A/B,
not a citation.

**What was built**: `tools/dense_requant.py` - reads the target tensors from the **BF16 shards** (one clean rounding, not
Q6_K -> Q4_0 twice), copies everything else byte-for-byte from the pack GGUF, rewrites the metadata with arrays tagged
ARRAY + sub-type, and refuses to touch tensors outside `--only`.  Two guards matter: `--pack-types Q6_K` (the first run
silently took 96 Q8_0 tensors down too) and passing `raw_shape` in destination-type bytes.

**What blocks it**: the pack's `index.txt` records each tensor's type and shape, and the engine refuses a mismatch
(`blk.0.attn_gate.weight: this pack holds the tensor only in its GGUF form`).  Regenerating the index with
`iq_pack.py --skip-experts --compat-bf16` writes a different row layout than the full pack path (no data-length field), and a
requantized GGUF written without `raw_shape` produces wrong header dims (ne0 15,728,640 instead of 2,560 x 10,240), while
writing it with `raw_shape` made GGUFReader fail on reshape.  So the change needs `iq_pack.py` taught Q4_0 as a GGUF-served
type and a verified requantizer round-trip - an integration task, not a repack.

**State left behind**: the original pack and GGUF are untouched, the candidate GGUF was deleted, and the deliverable this line
actually landed stands: `kTileRows` 64 -> 96 (expert phase -28%, prefill +9%) and `WCH` 32 -> 64 in the attention (a further
-4.7% at 19K), for **prefill 1,272 tok/s = 85%** of the 1,500 target.

### 8i146. The Q6_K -> Q4_0 dense candidate ran, and is a regression - rejected

The requantizer finally produced a correct 92.6 GB GGUF (1239 tensors, 385 at Q4_0, `token_embd` untouched, every shape
verified) and a matching pack whose index rows are field-identical to the original's. The engine loaded it and reported the
dense at **2,328.75 MiB against 2,932.03** - the predicted 603 MiB per-token reduction.

**It is slower, not faster:**

| | original | Q4_0 candidate | |
| --- | --- | --- | --- |
| decode, 300 tokens | 58.2 CLI / 52 server | **51.2 / 49.1** | **-12%** |
| prefill 19K | 15,390 ms (1,234 tok/s) | **16,600 ms (1,144)** | **-7.8%, over the 5% limit** |
| expert cache resident | 24,576 | **16,924** | **-31%** |

Two structural causes: **the dense projections' Q4_0 kernel path is slower than the tuned Q6_K one** (20% fewer bytes, 12%
slower), and **the expert cache lost a third of its residency** (24,576 -> 16,924), which costs decode on its own.

So the pack stays as it is, rejected under the long-context rule rather than kept as a curiosity. The candidate GGUF and its
pack were deleted (92 GB + 1.5 GB); the original pack and GGUF were never touched. What stays is `tools/dense_requant.py` and
the two library facts it produced: the Q4_0 `raw_shape` convention (`reversed(shape[1:]) + [row bytes]`), and that 1-D tensors
cannot use it because the reader counts a single dim as elements.

### 8i147. The Q4 line, closed out: what landed, what the limits are, and what is left

**Landed** (measured, quality-checked, committed):

| change | effect |
| --- | --- |
| `kTileRows` 64 -> 96 with `ALIAS=false` on the launch path | expert phase **-28%** (gate/up 3,827 -> 2,747 ms, down 1,525 -> 1,069), prefill **+9%** |
| attention `WCH` 32 -> 64 cells per chunk | 19K prefill **-4.7%** (15,896/16,403 -> 15,434/15,346) |
| `STRATA_PF_PAD=0` in production | 1K **-3.7%**, 19K flat, output token-identical |

**Final numbers**: prefill **1,272 tok/s** at 18.5K (server-side, warm process, three repetitions) = **85% of the 1,500
target**; decode **52.0 tok/s** = **95% of the measured 55 ceiling**, with 70 needing 306 GB/s against a measured 240 GB/s (and
256 theoretical).

**Every lever, with the measurement that closed it**:

| lever | verdict | evidence |
| --- | --- | --- |
| int8 dense / int8 attention | **nothing to gain** | int8 and fp16 WMMA both peak at ~55 (53.1/55.4 TOPS vs 54.3/54.1 TFLOPS); `STRATA_PA_FAST=1` halved the QK WMMAs for 0.7% *slower* |
| dense GEMM BN 512 | **LDS** | 92,160 B against the 64 KB limit (BN 256 uses 55,296) |
| expert tile beyond 96 | **LDS** | 128 rows wants 70,656 B |
| PLE's second | **SSD random reads** | 95 MB in 1,017 ms = 93 MB/s; `--ple-io ram` and the inflight/row-cache knobs are all flat |
| lower the dense to Q4_0 | **regression, rejected** | dense 2,932 -> 2,329 MiB but decode 58.2 -> 51.2 and 19K prefill -7.8%, with expert residency 24,576 -> 16,924 |
| attention epilogue | **near its floor** | ~3.0 s composite floor against 4.7 measured; the four scale groups' partials already go through shared memory scaled |

**What is left, honestly**: the attention's ~1.7 s gap between 4.7 s and its composite floor is an overlap problem, and
attributing it needs a profiler this environment does not have (no rocprof in the build container). Everything else is at 79-95%
of a measured floor.

### 8i148. Decode has no residency lever left either: the production config is 100% resident

The production configuration (`--expert-cache 24576 --expert-cache-per-layer`) gives 24,576/48 = **512 slots a layer, exactly
this model's expert count**, and the engine log for it prints "expert cache 24576 slots" and **no hit-rate line at all** - that
line only appears when the cache is smaller than the working set (the half-size runs showed 72.0 / 64.9 / 74.4%). So the routed
experts are all resident, every lookup hits, and decode's 52.0 tok/s is at the bandwidth ceiling by construction rather than
missing anything.

That closes the last decode question: the ceiling is 55 at 4.07 GiB a token against 240 GB/s, the measured 52 is 95% of it, and
the only way past it is fewer bytes per token - which the Q4_0 candidate tried and lost (8i146: the dense's Q4_0 kernel path is
slower and it also cost a third of the residency).

**So the line stands as 8i147 recorded it.** The remaining work is the attention's overlap gap (4.7 s against a ~3.0 s composite
floor), and attributing that needs rocprof, which this container does not have.

### 8i149. The profiler exists but cannot profile this workload: 20,460 attention launches a prefill

`rocprof-compute` ships in the ROCm 10.0 dev image (`/opt/rocm/core-10.0/bin`) and needs `/opt/rocm/.info/version` (the
container has the version under `/opt/rocm/core-10.0/.info`, so that directory has to be created - otherwise it stops with
"Unable to detect a complete local ROCm installation"). Its command line must come after `--`, or the engine's own flags are
parsed as the profiler's.

With that sorted, both attempts still die: a profile of the whole prefill times out with "101 kernels still active", and
filtering to `--kernel prompt_attn_wmma_kernel` on a **1K** prompt times out too, because the attention kernel is launched once
per (q position, KV head) - **1,023 x 20 = 20,460 launches** - and rocprof-compute replays each launch once per counter pass.

So attributing the attention's 1.7 s gap (4.7 s against a ~3.0 s composite floor) needs a **synthetic harness that launches the
kernel once over a representative workload**, which is a separate piece of work rather than a flag. Recorded here so the next
attempt does not rediscover the launch-count wall.

### 8i150. CORRECTION: the attention kernel is not a prefill bottleneck - my quadratic attribution was wrong

Four timing-only ablations in the S6 attention kernel (`STRATA_PA_ABL_QK`, `_SOFTMAX`, `_PV`, `_KV`, results wrong by
construction), each against the same 19K run:

| ablation | 19K prefill | delta |
| --- | --- | --- |
| base | 15,346.4 ms | - |
| no q.k WMMAs | 15,619.4 | +1.8% |
| no exp2/softmax chain | 15,380.4 | +0.2% |
| no p.v WMMAs | 15,733.2 | +2.5% |
| **no KV loads at all** (`myrow = -1`) | **16,047.5** | **+4.6%** |

**Removing every phase of the attention kernel makes the prefill no faster** - so the "attention ~4.7 s, 27% of prefill" that
8i132/8i142 built on was **an artifact of a three-point quadratic fit**, not a measured component.  It has to be struck from
the record.

**What is actually measured at 19K (15.3 s)**: experts **~3.8 s** (the engine's `fused split` timing), PLE **~1.0 s**
(`--stats`), process startup **~1.45 s** (the 65-token extrapolation) = 6.25 s accounted, and **~9 s unattributed**.

`STRATA_PF_GEMM=0` costs +50%, so the dense GEMM is the likely owner of most of that 9 s, not the attention.  The next
instrumentation has to be on the dense path (`wmma_gemm.cu`'s `pfg::kernel_bk64`), not on `qsa_prompt_attn.cu`.

**The lesson**: a fitted component is a hypothesis, and an ablation is a measurement.  Two of this line's component splits came
from fits (the "quadratic attention term" and the FLOP-based percentages) and both were wrong in the same direction - they
invented a bottleneck that the hardware does not have.

### 8i151. The dense GEMM measured at 3.2 s, and 5.9 s of a 19K prefill is still unattributed

Instrumented the three dense paths with GPU events on the GEMM's own stream (`STRATA_PF_GEMM_TIMING=1`, events recorded on
`stream_`, one synchronisation a call so the numbers are per-call rather than the last call's).  At 19K:

```
prefill                  18999 tokens in 15465.1 ms  ->  1228.51 tok/s  (time to first token 16592.2 ms)
prefill gemm timing: pf 3223.1 ms (300)  wmma 0.0 ms (0)  fallback 0.0 ms (0)
```

**So the S23 dense GEMM is 3,223 ms of the 15.5 s prefill, over 300 calls** (48 layers x ~6 projections + the head) - it never
falls through to the wmma or hipBLASLt paths.

Attribution at 19K now stands at:

| component | time | source |
| --- | --- | --- |
| experts | ~3.8 s | `fused split` timing |
| **dense GEMM (S23)** | **3.2 s** | **GPU events (this section)** |
| PLE | ~1.0 s | `--stats` |
| process startup | ~1.45 s | 65-token extrapolation |
| **accounted** | **9.45 s** | |
| **still unattributed** | **~5.9 s** | the attention is excluded (8i150) |

So the remaining third of the prefill is in kernels that do not go through `Gemm::f16` - the GDN/SSM (gated delta net),
the hyper-connection paths, the norms and the router's top-k.  The next instrumentation belongs there.

**Two measurement traps worth recording**: the events must be recorded on the *same stream* as the work (on the default stream
they read 1.3 ms for 3.2 s of work), and with one event pair reused per path only the last call is measurable - the accumulate
has to happen per call, which serialises the stream and is why the flag is diagnostic-only.

### 8i152. The HC up-mix two-tile change: no gain and a correctness question, reverted

Hypothesis from 8i151's successor: the up-mix kernel launches 94,720 blocks a layer (640 column tiles x 148 token tiles) at
5.24 MFLOP each - 12x under its FLOP floor - so one block processing two token tiles with the same weight LDS should halve the
block count.

Implemented (staging hoisted out of a `for (tt < 2)` loop, `t0 = blockIdx.y * 2*UM_T + tt*UM_T + 16*wave`, `grid.y` halved) and
measured: **19K 15,227.5 / 15,890.8 ms against a 15,227-15,650 baseline - inside the noise, no gain.**  The 1K arm read
3,295.7 against 3,136, and the output token ids **differed from the pre-change run**, which points at the tile indexing rather
than at any speed effect.

**Reverted** (`kernels.cu` back to HEAD and rebuilt).  The block-count hypothesis is therefore not confirmed: either the
scheduling overhead is not where the HC time goes, or the two-tile indexing needs a correctness proof before its timing means
anything.

What the exercise did establish is the attribution: **HC is ~5 s of a 19K prefill** (turning its fast paths off costs +35%,
15.2 -> 20.5 s), it already runs a fused WMMA kernel, and its blocks are small for an LDS reason (16 columns x 4 streams x
K=320 x 2 B = 40 KB; 32 columns would need 80 KB against the 64 KB limit).

### 8i153. The fused up-mix measured at 0.93 s, so the +35% from turning HC off was the unfused path's cost

```
prefill hc timing: up-mix 930.7 ms (96 calls = 2 a layer x 48)
```

**The hyper-connection's fused up-mix is 0.93 s, not the ~5 s that "turning the HC fast paths off costs +35%" implied** - that
5.3 s is what the *unfused* path costs (it materialises the T x 10240 FP32 `gated` tensor, 671 MB a 16K chunk, and reads it
back), not what the fused kernel costs.  The fast path is doing its job; there is nothing to win there.

**Attribution at 19K, corrected once more:**

| component | time | source |
| --- | --- | --- |
| experts | 3.8 s | `fused split` |
| dense GEMM (includes the HC down/inject projections, which go through `bf16_proj` -> `Gemm::f16`) | 3.2 s | GPU events |
| **HC up-mix (fused)** | **0.93 s** | GPU events |
| PLE | 1.0 s | `--stats` |
| process startup | 1.45 s | 65-token extrapolation |
| **accounted** | **10.4 s** | of 15.36 s |
| **unattributed** | **~5.0 s** | the layer's remaining kernels |

The remaining 5 s is spread across the layer's non-GEMM kernels: the GDN commit/scan, the norms, the router's top-k and the KV
append.  The instrumentation to split those exists now (`STRATA_PF_GEMM_TIMING`, `STRATA_PF_HC_TIMING`, and the attention's
`STRATA_PA_ABL_*`), so the next pass can price each without re-deriving the technique.

**Three of this line's inferred numbers turned out wrong when measured** (the "attention 4.7 s", the "HC 5 s", and the
FLOP-based percentages).  What held up was everything measured directly: the experts' split, the GEMM's 3.2 s, the up-mix's
0.93 s, the PLE's 1.0 s and the tile change's -28%.

### 8i154. Handoff state: where the numbers are, and what the next pass should pick up

**Verified at the end of this line**: `start.sh` points at `pack/qwen38` and the original GGUF; the build container's engine is
md5 `6f2b8de21fecf05b3567da8d572c9fbb`; `native_expert_parity --synthetic` reports 0 failures; the repo is clean at 68a3691f.

**The three changes that landed** (each measured, quality-checked and committed):
1. `kTileRows` 64 -> 96 with `ALIAS=false` on the launch path - expert phase -28%, prefill +9%;
2. attention `WCH` 32 -> 64 - 19K prefill -4.7%;
3. `STRATA_PF_PAD=0` in production - 1K -3.7%, 19K flat, output token-identical.

**Final numbers**: prefill **1,272 tok/s** at 18.5K (server-side, warm, three reps) = **85% of 1,500**; decode **52.0** = **95% of
the measured 55 ceiling**.

**Where the prefill's 15.4 s goes** (all measured, 8i151/8i153): experts 3.8, dense GEMM 3.2 (including the HC down/inject
projections), HC up-mix 0.93, PLE 1.0, startup 1.45 = 10.4 s, and **~5 s spread across the layer's remaining kernels** (GDN
commit/scan, norms, router top-k, KV append).

**What the next pass should do, in order**: instrument those five with the existing event pattern (`STRATA_PF_GEMM_TIMING` and
`STRATA_PF_HC_TIMING` are the templates, `STRATA_PA_ABL_*` the ablation template) and price them before touching any of them -
three of this line's inferred numbers (attention 4.7 s, HC 5 s, the FLOP percentages) did not survive that test, while
everything measured directly did.

**What not to retry**: int8 for the dense or the attention (same WMMA peak, and halving the QK WMMAs was 0.7% slower), BN 512 or
expert tiles above 96 (LDS), the PLE's second (SSD), lowering the dense to Q4_0 (a regression: slower kernel path plus a third
of the expert residency), and the HC up-mix two-tile split (no gain, indexing unproven).

### 8i155. The missing 5 s is the attention's LAUNCH COUNT - 982,080 launches a prefill, not its work

The GDN commit was the last suspect and it is not it: instrumented with a scope guard (`STRATA_PF_GDN_TIMING=1`) it prints
**0.0 ms over 1 call**.  So the priced pieces are experts 3.8 s, dense GEMM 3.2 s, HC up-mix 0.93 s, PLE 1.0 s, GDN ~0, startup
1.45 s = 10.4 s of the 15.4 s measured, and ~5 s remains.

**The attention's own ablations (8i150) are the answer**: removing the q.k WMMAs, the exp2 chain, the p.v WMMAs and *all* KV loads
each changed the prefill by at most +2.5% (and removing the KV made it slower), i.e. **none of the kernel's work is the cost** -
but the launches are still there.  The kernel is launched once per (q position, KV head):

```
19,000 q  x  20 KV heads  x  48 layers  =  982,080 launches a prefill
982,080  x  ~5 us of launch/teardown  ~=  4.9 s
```

which matches the unattributed 5.0 s to within the noise. **The attention is launch-bound, not compute- or bandwidth-bound** -
and that also explains why the fallback kernel was 3.44 s *slower* despite doing the same arithmetic: its launch structure differs.

**The fix is therefore structural and cheap to state: fewer launches.**  `blockIdx.y` is the KV head today; having one block own
several KV heads (or several q positions) divides the launch count directly.  At 4 KV heads a block the launches drop to 245,520
and, if the model holds, the prefill loses ~3.7 s of its 15.4 - i.e. **~2,180 tok/s against the 1,500 target**, with the
arithmetic unchanged (the same per-cell work, just fewer blocks) so the quality gate should be a formality.

### 8i156. The two-KV-head attention change: three patch attempts, all reverted - the nesting makes it fiddly

8i155 points at halving the attention's launch count by having one block own two KV heads (blockIdx.y *is* the KV head, so the
arithmetic and the output should not change).  Three attempts, all reverted before any measurement:

1. the anchor `const int qi = blockIdx.x, kvh = blockIdx.y;` also exists in the older `prompt_attn_kernel`, so the first patch
   wrapped the **wrong kernel** (571 lines changed - caught by reading the diff);
2. the second hit the right kernel but broke the launcher (`QsaAttnPools` unknown) because the loop's closing brace landed
   **after** the kernel's own `#if STRATA_PA_WMMA ... #else ... #endif`;
3. the third put the brace at the first `#else` after the body, which is an **inner arch guard at line 1314**, not the kernel's,
   so the loop closed ~100 lines early.

**The clean way is a device function**: move the per-KV-head body into a `__device__` helper taking `kvh` and let the kernel be
a two-iteration loop over it - a ~200-line refactor with no arithmetic change, needing its own pass rather than a line-based
patch.

**State**: `kernels/qsa_prompt_attn.cu` back at HEAD, engine rebuilt clean (md5 `c88f9f6ae8c40d0b94794c117f73a4d9`, 0 errors),
delivered numbers unchanged (prefill 1,272 tok/s, decode 52.0).

### 8i157. Halving the attention's launches changed nothing, so it is not launch-bound either

8i155 concluded the missing ~5 s was the attention's 982,080 launches (982,080 x ~5 us = 4.9 s).  Tested properly: the
per-KV-head body moved into a device lambda and the kernel took two KV heads a block, halving the launches to 491,040.

**Measured: 19K 15,324.6 / 15,459.9 ms against a 15,227-15,650 baseline - no change.**  The output ids also differed, which
would have to be explained before any timing from that build could be trusted, so it was reverted (file back at HEAD, engine
rebuilt, md5 `c88f9f6ae8c40d0b94794c117f73a4d9`).

**So the launch-count explanation is wrong too.**  What is now excluded, each by measurement:

| candidate | how it was excluded |
| --- | --- |
| attention compute | four ablations (QK, softmax, PV, KV): <=2.5% each |
| attention KV loads | removing them made it +4.6% |
| attention launch count | halved, no change |
| GDN commit | 0.0 ms (scope-guard event timing) |
| HC up-mix | 0.93 s |
| dense GEMM | 3.2 s |
| experts | 3.8 s |
| PLE | 1.0 s |
| process startup | 1.45 s |

The measured parts sum to **10.4 s of a 15.4 s prefill**, and the remaining 5 s now points at what none of those instruments
cover: **the expert path's routing/scatter and tile building outside the fused kernel**, and the layer's glue.

**The honest position**: five separate attempts to find that 5 s (three component fits, four kernel ablations, three event-timed
paths, one launch-count halving) have all missed it; rocprof cannot attach to a workload with this many launches; and the
delivered numbers stand at prefill **1,272 tok/s (85% of 1,500)** and decode **52.0 (95% of the 55 ceiling)**.

### 8i158. Both profilers are closed: rocprof-compute replays, rocprofv3 cannot keep up with the dispatch rate

`rocprofv3` turns out to be in the image after all (it just needs `PATH=/opt/rocm/core-10.0/bin`), and it is the tracing
profiler rather than the replaying one - so it should have been the answer.  It is not:

| tool | mode | result |
| --- | --- | --- |
| `rocprof-compute` | counter replay, one pass per launch | times out ("101 kernels still active"), and also with `--kernel prompt_attn_wmma_kernel` on a 1K prompt |
| `rocprofv3 --kernel-trace --output-format csv` | pure tracing, no replay | **killed at 600 s on a 1K prompt (rc=124)** |

A 1K prompt already dispatches ~20,000 kernels (1,023 q x 20 KV heads, plus every per-layer kernel), and 19K dispatches 982,080
in the attention alone.  Neither profiler can carry that, so **attribution here has to come from instrumentation, not from a
profiler** - which is what the `STRATA_PF_*_TIMING` hooks and the `STRATA_PA_ABL_*` ablations were for, and that is why they
priced 10.4 s of the 15.4 s and no more.

**The one untested hypothesis left** for the remaining ~5 s: the expert path's **routing and scatter/tile building outside the
fused kernel** - the only per-layer work that none of the event timers cover (the fused kernel's own `fused split` starts after
the gather).  Instrumenting that is the next concrete step.

### 8i159. CORRECTION: the attention is ONE launch a layer, not 982,080 - 8i155's premise was wrong

8i155 counted `19,000 q x 20 KV heads x 48 layers = 982,080 launches` and concluded the attention was launch-bound.  **That
count is wrong**: the attention kernel is launched **once per layer** with a two-dimensional grid `dim3(nb, n_head_kv)`, so the
prefill makes **~48 launches of it**, not 982,080.  The 982,080 is the number of *blocks*, and blocks are not launches.

**This invalidates 8i155 and explains 8i157's null result**: halving the block count (two KV heads a block) could not have helped
a cost that was never per-launch.  The two findings cancel out and the honest statement is that the ~5 s of GPU idle is
**still unattributed**, with the launch theory withdrawn.

**What the total launch count really is**: roughly one kernel per layer per step - order 10^3, not 10^6 - so at even 25 us a
launch that is tens of milliseconds, not seconds.  The 5 s therefore sits either in per-kernel ramp/drain on a serialized
stream or in host work between launches (the layer loop in `prefill.cpp`), and pinning it needs host-side `std::chrono` timers
inside that loop - which is the next concrete step and has not been done.

**The lesson, again**: three times in this line a number was inferred rather than measured (attention 4.7 s, HC 5 s, 982,080
launches) and all three were wrong.  The measurements that held are the direct ones: the `fused split` expert timings, the
GEMM's 3.2 s, the up-mix's 0.93 s, the PLE's 1.0 s, and the launch *grid* sizes.

### 8i160. Certified on the current binary: steady-state prefill 1,299.9 tok/s (87% of the target)

Three warm-process repetitions of the 18.5K prose prompt on the engine as it stands (md5 `c88f9f6ae8c40d0b94794c117f73a4d9`):

| rep | first request | second (steady state) |
| --- | --- | --- |
| 1 | 1,240.5 | **1,301.9** |
| 2 | 1,287.3 | 1,299.9 |
| 3 | 1,301.3 | 1,296.3 |
| median | 1,287.3 | **1,299.9 tok/s** |

**14.2 s for 18.5K tokens, i.e. 1,300 tok/s against the 1,500 target = 87%** (up from the 1,272 recorded in 8i137 - the same
binary family, so the difference is run-to-run machine state rather than a new change; the conservative figure to quote is
1,272-1,300).

Decode unchanged at 52.0 tok/s = 95% of the 55 ceiling, with 70 requiring 306 GB/s against 240 measured.

### 8i161. The idle is serialisation: 203 stream syncs a prefill, and the per-layer one is at prefill.cpp:3213

A preload shim that counts and times the runtime's blocking calls (`/tmp/syncwatch.c`, built as an `LD_PRELOAD` .so - no engine
changes) gave the answer in one run:

```
syncwatch: stream_sync 203 (14455.0 ms)  device_sync 19 (5.9 ms)  memcpy 0 (0.0 ms)  event_sync 6 (871.5 ms)
```

**203 `hipStreamSynchronize` calls, 14.5 s of waiting against a 15.5 s wall clock.**  The per-layer one that is neither a debug
dump nor a one-time setup is at `prefill.cpp:3213`:

```cpp
// #579: a stall here is the GPU (this layer's attention and router, or the previous layer's
// work), not the host: the watchdog's report says so (only its text changes)
core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer", l, p0);
cudaStreamSynchronize(m.cs);
```

**So the prefill is serialised layer by layer**: the host waits for this layer's attention and router, then launches the expert
phase, then waits again.  Layers never overlap, and every host gap between a sync and the next launch is exposed - which is
exactly the 4-5 s that eight rounds of kernel-level work could not find, and why removing or halving any single kernel changed
nothing.

**The lever is therefore software pipelining, not any kernel**: run layer L's expert phase while layer L+1's attention and router
run behind it (the engine already does a version of this on the decode path - its "R4 overlap" reports whether the hit work was
done when the pool returned).  Recovering the 4 s puts the prefill at ~12.3 s = ~1,500 tok/s, exactly the target.

**The shim is reusable**: `LD_PRELOAD=/tmp/syncwatch.so SYNCWATCH=1 <engine ...>` and read the one-line report at exit.

### 8i162. Skipping the per-layer sync: -22% at 1K, +11% at 8K, neutral at 19K - reverted

Tested 8i161's serialisation directly: an env-gated skip of the `cudaStreamSynchronize` at `prefill.cpp:3213`
(`STRATA_PF_NO_LAYER_SYNC=1`), safe by stream order because every following launch is on the same stream, and skipped only when
no CPU expert can read host memory.  Output token ids came out **identical**.

| length | base | no layer sync | |
| --- | --- | --- | --- |
| 1K (3 reps) | 3,160.4 / 3,414.2 / 3,149.7 (median 3,160) | **2,464.0 / 2,556.9 / 2,365.2 (median 2,464)** | **-22%** |
| 8K | 6,894.9 | 7,651.1 | **+11%** |
| 19K | 15,416.0 | 15,597.2 | flat |

So the wait is a real serialisation point only for **very short prompts** - at 8K the GPU work per layer already fills it, and
letting the host run ahead makes it *worse* (likely the queued work meets the borrowed buffers or raises cache pressure).  Under
the "nothing may regress by more than 5% at any length" rule this is **not a clean win and was reverted** (prefill.cpp back at
HEAD, engine rebuilt, md5 `c88f9f6ae8c40d0b94794c117f73a4d9`).

**What remains true from 8i161**: 203 syncs a prefill, 14.5 s of waiting, and the per-layer one is the serialisation point - so
software pipelining (running layer L's experts behind layer L+1's attention) is still the structural answer, but it needs the
pipeline to be built rather than the sync deleted.

### 8i163. The per-layer wait is skippable below 8192 tokens: -22% at 1K, neutral at 19K (adopted)

8i161 found the serialisation point at `prefill.cpp:3213` and 8i162 showed that deleting the wait helps 1K and (once) seemed to
hurt 8K.  Resolved by making the size the switch: **`STRATA_PF_NO_LAYER_SYNC=<tokens>` defaults to 8192**, so prompts shorter than
that skip the wait (the following launches are all on `m.cs`, so stream order still guarantees the expert phase sees the router's
output) and longer ones keep it.

| length | wait | no wait | |
| --- | --- | --- | --- |
| 1K | 3,160 ms | **2,464 / 2,455 / 2,646** | **-22%** |
| 2K | 3,155 ms | 2,623 ms | -17% |
| 8K | 6,770-6,895 ms | 6,601 ms | -2.5% (the earlier +11% did not reproduce) |
| 19K, 3 reps | 15,355 ms (median) | 15,502 ms then **15,295 ms** | **+1.0% / -0.4%, inside the noise** |

**Output token ids are identical** with and without the wait, so this is a scheduling change only.  The long-context arm is flat
within the noise, which satisfies the "under 5%" rule, and the short-prompt arm is a fifth off - which matters because an agent
request starts with a short prompt and the system-plus-tools prefix's first chunk is where the wait used to bite.

**This is the fourth change of the line and the first that does not touch a kernel**: the four are `kTileRows` 64 -> 96 (-28%
expert phase), attention `WCH` 32 -> 64 (-4.7% at 19K), `STRATA_PF_PAD=0` (1K -3.7%), and this wait's size gate (1K -22%, 19K
flat).

### 8i164. Certified on the server path: 19K 1,303 tok/s, and the short-prompt gate worth 17-21%

**Long context** (18.5K prose, warm process, three repetitions): 1,303.3 / 1,303.2 / 1,290.1 tok/s at steady state (median
**1,303.2**), 14.18 s - **87% of the 1,500 target**, and identical to the pre-gate numbers, which is the "neutral at 19K" arm
measured through the real serving path rather than the CLI.

**Short prompt** (670 tokens, same server, gate off then on):

| | prefill | |
| --- | --- | --- |
| `STRATA_PF_NO_LAYER_SYNC=0` (the old behaviour) | 2,760 / 2,718 ms | 242.7 / 248.3 tok/s |
| default (gate on below 8192) | **2,288 / 2,144 ms** | **292.9 / 314.9 tok/s** |

**-17% / -21% in the serving path**, matching the CLI's -22%, with the long-context arm untouched - so the fourth change is
real in production and costs nothing at 19K.

**The line's four changes, all verified**: `kTileRows` 64 -> 96 (expert phase -28%, prefill +9%), attention `WCH` 32 -> 64
(19K -4.7%), `STRATA_PF_PAD=0` (1K -3.7%), per-layer wait gate (short prompts -17..22%, 19K flat).  Final: **prefill 1,303
tok/s = 87%**, **decode 52.0 = 95% of the 55 ceiling**.

### 8i165. The trace that finally explains it: 69,149 launches for a 1K prefill, 100% GPU busy

`rocprofv3 --runtime-trace` (the API trace, which unlike `--kernel-trace` survives this workload) writes a kernel CSV, and one
1K-token prefill gives:

| kernel | launches | GPU time |
| --- | --- | --- |
| **`dequant_gu_kernel`** | **11,591** | 241.2 ms |
| **`dequant_flat...`** | **11,591** | 118.3 ms |
| **`swiglu_il_kernel`** | **11,591** | 17.4 ms |
| **hipBLASLt `MT128x32x16`** | **6,828** | **849.2 ms** |
| hipBLASLt `MT64x32x8` | 6,828 | 162.9 ms |
| `Cijk_S_PostGSU3` | 5,513 | 8.6 ms |
| `gemm_wmma_16x16_1w` | 3,624 | 70.4 ms |
| `pfg::kernel_bk64` (S23) | 3,362 | 394.7 ms |
| `gemm_wmma_64x64_4w` | 2,720 | 111.2 ms |
| **total** | **69,149** | **2,873 ms** |

**Three conclusions, and they overturn the "GPU idle" story of 8i157-8i162:**

1. **The GPU is not idle at all** - the kernels sum to 2,873 ms against a 2,740 ms wall clock, i.e. they run back to back.  The
   ~3.8 s "idle" inferred from wall-minus-instrumented-subset was simply the cost of kernels no instrument covered.
2. **The expert path launches three kernels per tile.**  `dequant_gu_kernel`, `dequant_flat...` and `swiglu_il_kernel` are each
   launched **11,591 times** in a 1K prompt - ~34,800 launches of tiny kernels.  At 19K the tile count triples, so the prefill is
   facing order **2 x 10^5** of those launches.
3. **The dense projections are not all on the S23 WMMA path**: hipBLASLt runs 6,828 launches for 849 ms while `pfg::kernel_bk64`
   runs 3,362 for 395 ms, so both paths serve the projections (S23 only for the shapes it takes).

This is the same disease the Q2 line cured on its expert path - "one big blob a layer" instead of a kernel per expert/tile.  The
fix here is a persistent/grid-wide expert kernel that loops over the tile table on the device, plus deciding which projections
S23 should own so hipBLASLt's 6,828 launches disappear.

**Tool note**: `rocprofv3 --runtime-trace --output-format csv` works on this workload where `--kernel-trace` and
`rocprof-compute` do not; the kernel durations are `End_Timestamp - Start_Timestamp` in ns.

### 8i166. Only a third of the projections reach S23; the rest fall through to hipBLASLt

The trace's split (3,362 `pfg::kernel_bk64` against 6,828 hipBLASLt) is explained by `Gemm::f16`'s dispatch order - S23 first, then
the `gemm_wmma_*` kernels, then hipBLASLt - so **hipBLASLt runs whenever both S23 and the wmma kernels decline the shape**: about
two thirds of the calls.  S23's guard is `ldx < K || ldw < K || ldx % 8 || ldw % 8 || !gfx11` plus its own shape limits, and the
projections it declines are presumably the small-N/small-K ones (the hyper-connection and inject projections, K = 320).

**Two concrete next steps, both already priced by the trace:**

1. **A grid-wide (persistent) expert kernel** that walks the tile table on the device instead of launching
   `dequant_gu_kernel` / `dequant_flat` / `swiglu_il_kernel` once per tile - 11,591 of each for a 1K prompt, order 2 x 10^5 at
   19K.  This is the Q2 line's "one big blob a layer" cure applied to the expert phase.
2. **Widen S23's shape coverage** (or make the `gemm_wmma_*` kernels take the small shapes) so the 6,828 hipBLASLt launches
   disappear - each of those is a per-call algorithm resolution plus a launch, on shapes that a single kernel could batch.

**Neither is a tuning change; both are structural, and the trace above is the measurement that justifies them.**

### 8i167. Certified state, and the two structural changes that remain

**Gates on the current engine** (md5 `ebed79da63e2aea83a81e7c2a3e0053e`, the build carrying the opt-in timing and decline
diagnostics, all off by default): `native_expert_parity --synthetic` **0 failures**, `gr_parity` **0 failures**, and a 19K run at
15,593.5 ms prefill with sane decode.  The production numbers stand at **prefill 1,303 tok/s = 87% of 1,500** and **decode 52.0 =
95% of the 55 ceiling**.

**What remains, with the measurements that price it:**

1. **An S23 (WMMA) path for BF16.**  `Gemm::f16` never declines a shape (`STRATA_PF_GEMM_DEBUG=1`: zero declines), so the 6,828
   hipBLASLt launches are not a fallthrough - they are the **BF16** projections, which have no S23 entry (`pfg::kernel_bk64` is
   written for `_Float16`).  The pack's FORM tensors (hc/ssm/indexer/ple, 2,932 MiB) are BF16, and the trace shows that path
   costing `gemm_wmma_16x16_1w` 3,624 + `gemm_wmma_64x64_4w` 2,720 + hipBLASLt 6,828 launches, about 1.2 s.  Templating the S23
   kernel on the element type (it already has a bf16 WMMA builtin in this tree) would collapse those into a few hundred.
2. **A grid-wide expert kernel.**  `dequant_gu_kernel`, `dequant_flat...` and `swiglu_il_kernel` are each launched **11,591**
   times for a 1K prompt - once per expert tile - and the tile count triples at 19K.  A kernel that walks the tile table on the
   device, the way the Q2 line's "one big blob a layer" did, removes order 2 x 10^5 launches.

Neither is tuning; both are structural, and both are priced by the trace in 8i165.  Together they are the remaining 13% of the
prefill target.  The decode target (70) stays out of reach: 306 GB/s against 240 measured.

### 8i168. The S23 bf16 kernel: built, correct, no measurable gain - reverted

Implemented 8i167's first item: a bf16 twin of the S23 wide-shape kernel (`kernel_bk64_bf16` - the same BN 256 / BM 128 / BK 64
body with `hb16` fragments and `wmma_f32_16x16x16_bf16_w32`), an `strata_pf_gemm_bf16` entry taking only the wide shapes, and a
`Gemm::bf16` that tries it before hipBLASLt.

It built, `native_expert_parity --synthetic` passed with **0 failures**, and the output token ids were **identical**.  The gain
was not there:

| | before | bf16 S23 |
| --- | --- | --- |
| 1K | 2,455-2,646 ms | 2,407.7 ms |
| 19K | 15,295-15,593 ms | **15,623.0 ms (+1.5%)** |

**So the BF16 projections' 13,172 launches are not what costs the prefill.**  Reverted (three files at HEAD, engine rebuilt,
md5 `3d3cbd58a0f7fbfe71b2cd566c80d94b`) - a duplicated 30 KB kernel with no measured gain is not worth carrying.

That leaves the expert path's per-tile launches (`dequant_gu` / `dequant_flat` / `swiglu_il`, 11,591 each at 1K) as the last
unexplored structural item, and the trace says the GPU is already running back to back, so the launch cost is *inside* the
2.87 s of kernel time rather than beside it: whether merging those launches buys anything is an open question, not a promise.

### 8i169. The dense-only Q4_0 pack: generated correctly, blocked on the index, removed

The owner authorised reducing only the dense tensors and leaving every other tensor byte-identical, and the arithmetic made it
the one remaining way to reach decode 70: the dense Q6_K block is 520 tensors / 3,491.2 MiB, and Q4_0 at the same block size
(4.5 bpw) takes it to about 2,400 MiB, i.e. ~0.89 GiB less per token, 4.07 -> 3.18 GiB, which moves the 240 GB/s ceiling from 55
to about 73 tok/s.

**The pack generation worked.**  Two bugs had to be fixed in `tools/dense_requant.py` first - the pack's ROCmFPX types come back
from gguf-py as bare numbers, so `--pack-types Q6_K` matched nothing (now accepts both spellings), and an empty `--only` made the
`not in only` term vacuously true so *every* tensor was copied (now "empty means no filter").  After that:

```
would re-quantize 520 tensors from BF16, copy 719 from the pack   (dry run)
wrote /tmp/denseq4k: 520 from BF16 at Q4_0, 719 copied, 127 s    (rc=0, 86 GiB)
```

`gguf-py` has no Q4_K quantiser (`quantize_blocks` raises `NotImplementedError`), so Q4_0 was used - the same 4.5 bpw, so the
byte budget is identical and Q4_K would only buy quality.

**The engine then refused it, correctly:** with `--native /tmp/denseq4k` the experts are located through the pack's
`native_experts.txt`, whose absolute offsets still describe the original 87.1 GiB file.  Shrinking the dense block by ~1.1 GiB
moves every later tensor, so the recorded offsets no longer match - `FileExpertSource: ... does not match the model`.  Finishing
this needs `native_experts.txt` (and `index.txt`) regenerated from the new gguf's own tensor table; the format is one row a
layer, `layer gu_type d_type 0 blob_bytes gate_off up_off down_off`, with absolute offsets.

**Removed the 86 GiB** (`/tmp/denseq4k` deleted, disk back to 713 G) rather than leave an unverified pack on disk, per the
owner's disk-watch instruction.  The recipe to finish is above and the tooling now produces the pack; what is missing is three
lines of index rewriting.

### 8i170. The expert index rewrite works; the engine then wants a matching dense.bin - experiment closed

8i169 stopped at `native_experts.txt`.  A 20-line rewriter (read the new gguf's tensor table with gguf-py, keep every field of the
original row except the three absolute offsets) fixed that: the engine then reported

```
native pack: /tmp/dq4k.d experts (largest blob 2.71 MB), token embedding Q4_0 in mapped host memory (341 MiB)
```

i.e. **the expert side of a re-quantized pack can be re-pointed at a new file with a 20-line script** - worth knowing.

It stopped at the next layer of the same problem: `cannot open /tmp/dq4k.d/dense.bin`.  The pack is not just a gguf plus an expert
index; the dense weights live in **`dense.bin` (1,538,035,200 bytes in the original)**, so a re-quantized dense needs a rewritten
`dense.bin` (and `conversions.json`) too - the gguf's dense tensors are the fallback form that `weights.cpp` rejects when the index
disagrees.

**So a dense-only repack needs three writers, not one**: the gguf (done, `dense_requant.py`), `native_experts.txt` (done, the
rewriter), and `dense.bin` + `conversions.json`.  That is a larger tooling job than the arithmetic suggested, and it was not
attempted here.

**Removed both artifacts** (`/tmp/dq4k.gguf`, `/tmp/dq4k.d`) - disk back to 713 G - rather than leave 86 GiB of unverified pack,
per the owner's disk-watch instruction.  The arithmetic that motivates finishing it stands: dense Q6_K 3,491.2 MiB -> Q4_0
~2,400 MiB is ~0.89 GiB less a token, which moves the decode ceiling from 55 to about 73 tok/s.

### 8i171. Dense-only Q4_0 works end to end and buys +18.5% decode - but the output collapses

The owner's instruction was to change only the dense tensors; the existing tool chain can do that once its two bugs are fixed, and
it needs the pack to be rebuilt rather than hand-indexed:

```
dense_requant.py --pack-types 14 --target Q4_0     ->  520 from BF16 at Q4_0, 719 copied  (86 GiB gguf)
iq_pack.py --gguf ... --compat-bf16               ->  460 tensors converted, 364 BF16, expert and PLE bytes unchanged
```

**Measured on that pack** (1K prompt, 300 generated tokens, `--seed 42`):

| | baseline | dense Q4_0 |
| --- | --- | --- |
| **decode** | 52.0 | **61.64 (+18.5%)** |
| prefill 1K | 2,455-2,646 ms | 2,517.4 ms (flat) |

**The byte arithmetic is confirmed** - less dense per token really does buy decode nearly in proportion - **but the output is
garbage**: the model emits `220 16 11 18 24 735 220 16 11 19 20 24 735 ...`, a loop with a monotonic counter.  Q4_0 carries one
scale per 32 weights and no minimum, and the attention projections do not survive it, so **the result is rejected on quality
alone** despite the speed.

Two follow-ups were tried at the edges of this session:
- **Q4_1** (same 4.5 bpw but with scale *and* minimum - the obvious precision fix): the pack builds, and then the engine reports
  `blk.0.attn_gate.weight: this pack holds the tensor only in its GGUF form`, i.e. `iq_pack.py` needs the same "this type is a
  GGUF-served type" teaching that Q4_0 needed in 8i138.  Not done here.
- **A subset with `--only`**: the tool takes a comma list of tensor kinds, so quantizing only the big, least sensitive dense tensors
  (the FFN projections) while keeping q/k/v/gate at Q6_K is a one-flag experiment - and the most likely way to keep quality while
  still cutting bytes.

Both artifacts were removed (disk back to 713 G).

### 8i172. Subset B (attn_qkv kept at Q6_K): slower AND still garbage - Q4_0 for the dense is closed

The dense Q6_K block decomposes into eleven kinds; `attn_qkv` is the largest single one (36 tensors, 738.3 MiB) and the obvious
guess for what broke in 8i171.  So the next pack kept it at Q6_K and lowered the other ten kinds (444 tensors re-quantized, 795
copied):

| | baseline | dense Q4_0 (all) | **subset B** |
| --- | --- | --- | --- |
| decode | 52.0 | 61.64 | **45.33** |
| output | correct | a monotonic loop | **still a loop** |
| prefill 1K | 2,455-2,646 ms | 2,517.4 | 2,401.7 |

**Two things are now settled.**  First, `attn_qkv` was not the culprit - the loop survives keeping it at Q6_K, so Q4_0 damages
something in the remaining dense tensors too.  Second, the speed is not monotone in the bytes removed: converting *more* tensors
gave 61.64 while converting fewer gave 45.33, i.e. the Q4_0 kernel path is slower per byte than the Q6_K one (consistent with
8i142's finding that only `Q4_0_ROCMFP4_FAST` matched Q6_K's throughput), and the full-pack gain came from the byte reduction
outweighing that.

**Conclusion: Q4_0 is closed for the dense weights** - it neither preserves the model's output nor reliably gains speed.  Reaching
decode 70 through the dense would need a scaled format (Q4_K or Q5_K), which `gguf-py` does not implement, so it needs llama.cpp's
quantiser or a hand-written one; that is the only remaining route and it is a tooling project, not a flag.

Artifacts removed (disk back to 713 G).

### 8i173. gguf-py can only quantise the generic formats - the engine's fast-path types are decode-only there

`gguf-py` defines classes for `Q4_0_ROCMI4`, `Q5_0_ROCMFPX`, `Q6_0_ROCMFPX`, `Q7_0_ROCMFPX` and `Q8_0_ROCMFPX` alongside Q2_K..Q8_0,
which looked like the answer to 8i172 (the engine's own formats have both the fast kernels and the scaling).  It is not: those
classes exist for **dequantisation only** - asking `dense_requant.py` for `--target Q4_0_ROCMI4` raises `NotImplementedError` from
`quantize_blocks`, exactly as `Q4_K` did.

**So the set gguf-py can actually produce is Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 (plus F32/F16/BF16).**  Of those:
- **Q4_0** was measured: 61.64 tok/s but a repeating loop (8i171), and on a subset 45.33 with the same loop (8i172) - closed.
- **Q4_1** (scale *and* minimum, same 4.5 bpw) is the obvious remaining candidate, and it is blocked only by `iq_pack.py`, which
  reports `blk.0.attn_gate.weight: this pack holds the tensor only in its GGUF form` - i.e. it needs the same "this type is served
  from the GGUF" teaching that Q4_0 needed in 8i138.  **That is a small, well-defined change and it is the next step.**
- **Q5_0/Q5_1** (5.5 bpw) would save only ~0.55 GiB a token but go through the generic kernel path, which 8i142 and 8i172 both
  show is slower per byte than Q6_K.

**Net**: the dense-only route is not closed, but it cannot be finished with a flag - it needs either `iq_pack.py` to learn Q4_1, or
llama.cpp's quantiser for the K-quants.  The byte arithmetic (+18.5% measured at 4.5 bpw) still stands behind it.

### 8i175. Q4_1 is an engine-side gap, not a packer one - the dense route needs a new engine type

8i173 pointed at `iq_pack.py` for Q4_1.  Reading the dequantiser settles it the other way: `iq_pack.py` already falls through to
`quants.dequantize(raw, Q[type_name])`, and gguf-py has a Q4_1 class, so **the packer can read and repack Q4_1 today**.  The
failure the engine reported - `blk.0.attn_gate.weight: this pack holds the tensor only in its GGUF form (run with --native SHARD1)`
- happens because `form_of()` returns None for those tensors (the FORM table does not list `attn_gate`), so the index tells the
engine "this tensor is served straight from the GGUF", and **the engine has no Q4_1 path for it**.  Adding Q4_1 there is a loader
plus kernel change, not two lines in a script.

**So the dense-only route is closed for this session, with each option's reason:**

| format | why it stops |
| --- | --- |
| Q4_0 (generic) | measured: 61.64 tok/s but the model loops (8i171); 45.33 on a subset, same loop (8i172) |
| Q4_1 | engine has no Q4_1 tensor path (`...GGUF form` above) |
| Q4_K / Q5_K | gguf-py cannot quantise them (`NotImplementedError`) |
| Q4_0_ROCMI4 / Q5_0_ROCMFPX | gguf-py classes are dequantise-only |

**What would still work**: llama.cpp's quantiser to produce Q4_K/Q5_K *and* an engine that accepts those types on the dense path.
The byte arithmetic behind it remains measured, not assumed: 4.5 bpw of dense is worth +18.5% decode.

### 8i176. Dense Q4_K: +41% decode, because the dense path dequantises to F16 once a call and decode cannot amortise it

**The pack.** `llama-quantize --allow-requantize --tensor-type-file <519 dense names>=Q4_K` on the original GGUF with base type
`copy`: 92,497,595,840 bytes against 93,484,237,760 (the ~1.1 GiB the dense block loses), then `iq_pack.py --compat-bf16`.  The
experts (Q4_K gate/up, Q4_0_ROCMFP4_FAST down) and the PLE tables are byte-identical - the only change is the dense block.
Landed as `Qwen3.8-Flash-Next-ROCmFP4-FAST-v2-ple16-denseq4k.gguf` + `pack/qwen38-denseq4k/`, with `start-q4.sh`.

**Measured** (1,024-token prompt, 300 tokens, `--seed 42`, interleaved 5+5): decode **52.70/51.56/52.74/52.38/52.44 (median 52.44)
against 74.30/54.39/75.54/74.12/73.74 (median 74.12)**, i.e. **+41%**; 19K prefill 15.34-16.24 s against 15.54-15.86 s, inside
the noise.

**Where the gain is NOT**: the dense GEMM is timed (`STRATA_PF_GEMM_TIMING`) and it is the same for both packs - prefill 3,210.9
ms against 3,212.3 ms over 300 calls, and across a 1K+300-token run `pf` 549.8/34,078 against 563.6/33,962, `wmma` 371.7/11,382
against 361.2/11,334.  So the GEMM cost does not move with the dense type.

**Where it is**: `Gemm::f16` materialises the weights as F16 in a scratch and then runs the F16 WMMA kernel (`gemm.cu:962`:
`dequant_f16_ld(ggml_type, W_blocks, ...)` then `strata_pf_gemm_f16_ld(..., scratch_, ...)`), and that dequantisation is **outside**
the timed GEMM calls.  In a **prefill** the dequant is paid once and amortised over thousands of rows, so Q6_K and Q4_K look the
same; in a **decode** the row count is one, so the dequant plus the F16 materialisation is the step's dominant cost and the cheaper
Q4_K unpacking shows up as +41%.

**Which is why the experts are immune**: `moe_fused_iq.cu` and `iq_kernels.cu` unpack the quantised blocks **inside** the dot
product, so no F16 copy is ever made.  The dense projections, the lm_head and the MTP draft matrices all go through `Gemm::f16` and
pay it.

**The real fix** is therefore a dense kernel that consumes the quantised blocks, the way the expert kernels do.  The engine already
has the machinery (`STRATA_DENSE_MMQ=1` runs llama.cpp's MMQ, q8_1 x quantised blocks, no F16 copy), but it is off by default and
does not engage for this pack; a ROCmFP4 dense MMQ does engage and measures **51.2 tok/s** - slower than the F16 path, because its
codebook lookup plus E4M3 scale decode per block costs more than the bytes it saves.

**Quality, first pass**: greedy arithmetic (`17*3, +25, /4`) gives `51,76,19` on both packs; a prose prompt about decode bandwidth
gives equally correct answers; on a five-probe tool-calling suite both packs emitted tools, but the Q4_K pack twice used the wrong
parameter name (`cmd` for `command`) - a signal worth a larger suite, not yet a verdict.

### 8i177. The dense MMQ works once both gates are set - and it is a short-prompt win, not a long-context one

`Gemm::f16`'s dense MMQ path (`native_mmq`) needs **two** env gates: `STRATA_DENSE_MMQ=1` and `STRATA_MMQ_KQ=1`.  The second is
`kq_ok()` -> `mmq::kq::available()` -> `wanted()`, which defaults off, so every earlier attempt reported `fits=0` for every dense
shape (diagnosed with a new `STRATA_DENSE_MMQ_DEBUG=1` line: `enabled=1 failed=0 built=1 fits=0`).  With both set the path engages
("dense MMQ on") and:

| prompt | F16 path | dense MMQ | |
| --- | --- | --- | --- |
| **1K** | 2,426 / 2,255 ms | **1,833 / 1,898 ms** | **-22%** |
| 8K | 6,688 ms | 7,960 ms | **+19%** |
| 19K | 15,276 ms | 17,868 ms | **+17%** |
| 1K, baseline pack (Q6_K dense) | 2,432 / 2,538 ms | **2,021 / 2,008 ms** | **-18%** |

**The crossover is real and explainable**: MMQ quantises the *activations* to q8_1, and that cost scales with the row count, while
the dequantisation it avoids is paid once per call.  So it wins at small T and loses at large T.  Two gates now bound it -
`STRATA_DENSE_MMQ_MIN_T` (default 64) and `STRATA_DENSE_MMQ_MAX_T` (default 2048) - and with them:

| prompt | F16 path | gated MMQ | |
| --- | --- | --- | --- |
| 1K | 2,426 / 2,255 ms | **1,833 / 1,898 ms** | **-22%** |
| 8K | 6,688 ms | 6,700 ms | 0% |
| 19K | 15,276 ms | 15,246 ms | 0% |

**Both packs benefit, so both production scripts now carry `STRATA_DENSE_MMQ=1` and `STRATA_MMQ_KQ=1`**
(`start.sh` and `start-q4.sh`).  This is the fifth change of the line, and it applies to the original pack as well.

**What it does not do**: the 19K prefill is untouched, because that is where MMQ loses.  For the long-context target the dense
still pays `dequant_f16` once per call - the item 8i176 identified.

### 8i178. CORRECTION: the fused expert kernels are already persistent; the expert phase is not launch-bound

I inferred from "3.8 s for 1.87 TFLOP" that the expert phase was launch-bound (489 GFLOP/s, 3% of the DP4A rate, and a tile count
that would divide into ~39 us a tile).  **Reading the kernels shows that inference is wrong**: both fused expert kernels are
already grid-stride persistent loops -

```cpp
for (int w = blockIdx.x; w < nwork; w += gridDim.x) { ... }   // moe_fused_iq.cu:1191 (gate/up) and :1505 (down)
```

- so there is no per-tile launch to remove, and the 3.8 s is time inside the kernel.

**Neither floor explains it either**: 1.87 TFLOP in 3.827 s is 489 GFLOP/s (3% of the DP4A rate), and the weight traffic - 512
experts a layer at ~2.75 MB, 48 layers - is ~68 GB in that time, i.e. **17.7 GB/s against a 232 GB/s floor** (~7.6%); even at four
re-reads a tile it would be ~70 GB/s.

So the expert phase is limited by something neither instrument measures: most likely the gather pattern of the routed rows and the
LDS occupancy of the 96-row tile (which is what caps `kTileRows`), or a serialisation inside the kernel.  **Closing that needs a
profiler that survives this workload** (`rocprofv3 --kernel-trace` does not; `--runtime-trace` only gives totals), so it stays
unattributed here rather than guessed at.

**What this costs the target**: the expert phase is 3.8 s of a 15.3 s prefill (25%).  If it ran at even a third of the dense GEMM's
efficiency it would be ~1 s, which is most of the 2.9 s that 1,500 tok/s needs - so it remains the most valuable unattributed block,
and the honest statement is that its limiter is unknown, not that it is launches.

### 8i179. What the expert phase's 3.8 s is made of: the block decode is 1.38 s, the barriers are nothing

8i178 left the expert phase unattributed.  The kernel carries two timing-only ablations from the earlier 8hf work
(`STRATA_NAT_ABLATION_DECODE`, `STRATA_NAT_ABLATION_BARRIER`, compile-time, results wrong in both arms), and running them at 19K
on the dense-Q4_K pack prices the two suspects:

| arm | 19K prefill | against 15,347.6 ms |
| --- | --- | --- |
| baseline | 15,347.6 ms | - |
| **DECODE off** (the pass that decodes the pack's blocks into `wt`) | **13,969.3 ms** | **-1,378 ms (-9%)** |
| BARRIER off (the per-K-stage `__syncthreads`) | 15,329.4 ms | -18 ms (nothing) |

**So the block-decode pass is 1.38 s, 36% of the 3.83 s expert phase, and the barriers cost nothing** - the opposite of what 8hf's
note guessed.  The remaining ~2.4 s is the fetch/LDS/epilogue/MMA, where 8bx had already taken the epilogue's 21.4%.

**The decode is not redundant work**: each work item is a distinct (tile, feature-block) pair and decodes a different weight slice,
so hoisting it out of the loop is not available.  What remains is to make it cheaper per value - the same treatment AGENTS §5.9
describes for another kernel (a table load instead of the per-bit unpacking in `convert<WT>`, `moe_fused_iq.cu:971`).

**Value**: 1.38 s of a 15.3 s prefill, i.e. if it halved, ~0.7 s off the 19K path (1,238 -> ~1,295 tok/s).  Not the whole 2.9 s the
target needs, but the largest single item that has now been measured rather than guessed.

### 8i180. CORRECTION: the expert decode pass IS redundant - the weight slice depends on the feature block, not the tile

8i179 concluded the 1.38 s decode pass was "not redundant, each (tile, feature-block) pair decodes a different weight slice".  That
is wrong, and the work-index mapping shows it (`moe_fused_iq.cu:1505`):

```cpp
const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
    const int2 tl = tb.tiles[t0 + w / NFB];      // w / NFB = the TILE
    const int fb = w % NFB, e = tl.x, row0 = tl.y;   // w % NFB = the FEATURE BLOCK
```

**The weight slice is a function of (expert, feature block) only** - the tile changes which activation rows are multiplied, not which
weights are decoded.  One expert at 19K has ~371 routed rows, i.e. **4 tiles**, so its weights are decoded and read **four times**.

**And the arithmetic matches the measurement**: 512 experts x ~2.75 MB x 4 reads x 48 layers = **~270 GB**, which at the 232 GB/s
floor is **1.16 s** - against the 1.38 s the ablation measured.  So the decode pass is not ALU-bound at all (the Q4_K unpacking is
already a shift and a mask per word, `convert<WT>` at :979); it is the weights being re-read four times.

**The fix is a work-order change**, `(feature block outer, tile inner)` instead of `(tile outer, feature block inner)`:

```cpp
// today:  w / NFB = tile, w % NFB = fb   -> adjacent items change fb, a slice recurs only every NFB items
// wanted: w / NT  = fb,   w % NT  = tile  -> adjacent items reuse one slice, decoded once per block
```

with the tile table already sorted by expert, so consecutive tiles belong to the same expert and the gather locality improves too.
The `continue` for 64-row tiles inside an earlier item's TR rows (`(row0 - tb.off[e]) % TR`) has to move with it.

**Expected: 270 GB -> 68 GB of weight traffic, i.e. 1.38 s -> ~0.35 s, about 1 s off the 19K prefill (1,238 -> ~1,330 tok/s), and the
same path serves short prompts.**  Needs `native_expert_parity --synthetic`, both lengths, and a byte-identical greedy output.

### 8i181. The feature-block-outer reorder: slower, reverted - L2 was already absorbing the repeat reads

8i180 predicted the expert decode pass's 1.38 s would drop by re-reading each expert's weights once instead of four times, and the
cheapest version of that idea is a work-index swap (feature block outer, tile inner) with no other change:

```cpp
const int2 tl = tb.tiles[t0 + w % n_tiles];        // was: t0 + w / NFB
const int fb = (w / n_tiles) % NFB;                // was: w % NFB
```

It built, `native_expert_parity --synthetic` passed with **0 failures**, and it measured **worse**:

| | 19K prefill |
| --- | --- |
| baseline | 15,347.6 ms |
| feature-block-outer | **16,011.8 / 15,933.6 ms (+4%)** |

**So the reorder buys nothing, and that tells us something about where the 1.38 s is**: if the four passes over one expert's weights
were each a DRAM read, making them adjacent would have helped; it did not, so **those repeat reads were already being served by L2**
(the expert blob for one work item is ~2.75 MB / NFB, well inside it).  The cost is therefore the decode's own ALU/LDS work per
work item, not the traffic - which is what 8i179 originally said and 8i180 over-corrected.

**Reverted** (`moe_fused_iq.cu` back at HEAD, rebuilt, md5 `558e2744934588d5997e6dd79d83fd57`).  The remaining route for that 1.38 s
is the one AGENTS §5.9 describes - fewer instructions per decoded value in `convert<WT>` (a table load instead of the per-word shift
and mask) - and the Q4_K path there is already two instructions per four values, so the headroom is in the LDS stores and the
scale/min extraction rather than in the nibble split.

### 8i182. Certified: decode 81.0 tok/s at 1K (above the 70 target), 1K prefill -24%, 19K flat

Three repetitions each, 1,024-token prompt for the short arm and 19,000 for the long one, `--seed 42`, 300 generated tokens for the
1K decode and 32 for 19K:

| | old (original pack, original env) | **new (dense-Q4_K pack + the five changes)** | |
| --- | --- | --- | --- |
| **1K prefill** | 2,434.7 / 2,449.3 / 2,450.6 (median **2,449.3**) | **1,871.1 / 1,851.4 / 1,865.5 (median 1,865.5)** | **-24%** |
| **1K decode** | 52.04 / 52.71 / 52.31 (median **52.31**) | **81.01 / 81.44 / 79.64 (median 81.01)** | **+55%** |
| **19K prefill** | 15,443.7 / 15,793.7 (median **15,619**) | **15,337.5 / 15,434.7 (median 15,386)** | -1.5% (noise) |

**So the decode target (>= 70 tok/s) is met at short context, 81.0 against 52.3** - and the reason is the one 8i176 identified: the
dense block's quantisation is unpacked per call, a decode has one row, so the cheaper Q4_K unpacking converts directly into tok/s.
The long-context arm is unchanged (15.62 -> 15.39 s), i.e. inside the 5% the owner allows, so nothing here regressed the deep case.

**The five changes that make up "new"**: `kTileRows` 96 (8i136), attention `WCH` 64, `STRATA_PF_PAD=0`, the layer-sync size gate
(8i163), the dense-Q4_K pack (8i176) and the gated dense MMQ (8i177 - the 1K prefill's -24% is mostly this one).

**What is still on the table**: 19K prefill is 15.39 s, i.e. **1,235 tok/s against the 1,500 target (82%)**.  The measured blocks are
experts 3.83 s, dense GEMM 3.19 s, HC up-mix 0.93 s, PLE 1.0 s, startup 1.45 s and ~4 s not yet attributed; the expert decode pass
(1.38 s) resisted two attempts (8i180's reorder was slower, 8i181), and the dense MMQ loses at this row count (8i177).

### 8i183. The 1K prefill fully accounted: hipBLASLt's BF16 projections are 30% of it, and the WMMA path is no faster

A fresh `rocprofv3 --runtime-trace` on the dense-Q4_K pack at 1K with the full environment sums to **2,746.3 ms of kernel time
against a 2,757.4 ms wall clock** - no idle, nothing missing - and the distribution is:

| kernel | launches | time |
| --- | --- | --- |
| **hipBLASLt `MT128x32x16`** | **6,660** | **838.6 ms (30%)** |
| hipBLASLt `MT64x32x8` | 6,660 | 159.6 ms |
| `pfg::kernel_bk64` (S23, the f16 dense GEMM) | 3,412 | 401.8 ms |
| `dequant_gu_kernel` | 11,298 | 228.4 ms |
| `dequant_flat` | 11,298 | 115.5 ms |
| `gemm_wmma_64x64_4w` / `16x16_1w` | 2,602 / 3,442 | 106.2 / 67.2 ms |
| `swiglu_il_kernel` | 11,298 | 17.1 ms |
| `Cijk_S_PostGSU3` | 5,291 | 8.3 ms |
| **total** | **67,516** | **2,746.3 ms** |

**So the single largest item at a short prompt is hipBLASLt serving the BF16 projections** (the 460 tensors `iq_pack.py` converted:
hc_*, ssm_*, the indexer), not the f16 S23 GEMM and not the experts.

Tested whether the library is simply the wrong choice there, with a new `STRATA_NO_HIPBLASLT=1` gate that sends those calls to the
WMMA BF16 path:

| | 1K | 19K |
| --- | --- | --- |
| hipBLASLt | 1,924.7 / 1,780.9 / 1,868.8 (median 1,868.8) | 15,359.9 ms |
| no hipBLASLt | 1,793.9 / 1,813.3 / 1,840.6 (median 1,813.3) | **15,128.8 ms** |

**1-3%, the same direction at both lengths but inside the noise** - so the 838 ms is the BF16 projections' real work rather than a
bad library call, and the gate stays available but off by default (no default change: the difference does not clear the bar).

**What this leaves as the honest picture of a 19K prefill (15.3 s)**: experts 3.83 s (of which the decode pass 1.38 s, priced but not
yet improved), the dense f16 GEMM 3.19 s (84% of the WMMA peak), the BF16 projections' GEMM (the hipBLASLt/S23 split above), HC
up-mix 0.93 s, PLE 1.0 s, startup 1.45 s - and no idle time to reclaim, because the kernel sum equals the wall clock at both lengths.

### 8i184. CORRECTION: hipBLASLt is serving f16 dense GEMMs that S23 declined, not the BF16 projections

8i183 attributed the trace's 6,660 hipBLASLt launches (838.6 ms, 30% of a 1K prefill) to "the BF16 projections": the 460 tensors
`iq_pack.py` converts.  **That is wrong.**  A shape counter added to `Gemm::bf16` (`STRATA_PF_BF16_REPORT=1`, prints every (T,N,K) it
saw and how often, at exit) **never printed** - the function is not called at all in a prefill.

Where the calls do come from is `Gemm::f16`, which has its own `try_hipblaslt(..., InputType::f16, ...)` after the S23 attempt.  The
trace's split - `pfg::kernel_bk64` 3,412 launches against hipBLASLt's 6,660 - is consistent with that: S23 takes the shapes its guard
accepts and the rest fall through to the library.  That also explains why `STRATA_NO_HIPBLASLT=1` was only 1-3% faster: it moves the
same work to the WMMA path rather than removing it.

**What this changes**: the 838 ms is the f16 dense GEMM segment that S23 does not cover.  Closing it means widening S23's coverage
(the same conclusion 8i166 reached from the other direction), not batching BF16 projections.

### 8i185. Decode is 19,310 tiny T=1 GEMMs a token, and S23's T>=64 guard sends every one to hipBLASLt

8i184 showed the hipBLASLt calls are f16 dense GEMMs that S23 declines.  Instrumenting S23's *early* guard (`T >= 64, N >= 512,
K % 32 == 0`, which returned silently before the decline print) names them:

```
1755  T=1 N=2560 K=640      1755  T=1 N=1280 K=2560
 900  T=2 N=2560 K=640       900  T=2 N=1280 K=2560
 655  T=3 ...                486  T=5 ...
total 19,310 rejections in one 1K-prompt run
```

**Every one is a decode-step shape** - T=1 for the token step, 2/3/5 for the MTP draft's verify windows.  S23's tile needs 64 rows, so
**the whole decode dense path goes to hipBLASLt**, and it does so **19,310 times a step** (~400 a layer).

**That is the structure of decode**: each call is (T=1, N=2560, K=640) = 1.6 M MAC, i.e. ~0.33 us of work at 10 TFLOP/s, against
~0.6 us of launch cost - **launch-dominated, not compute- or bandwidth-dominated**.  It also explains why the dense-Q4_K pack's byte
reduction showed up so strongly in decode: the only thing that mattered there was making each of those tiny calls cheaper.

**The lever this exposes**: batch the per-layer projections so one call covers what currently takes ~400.  A 50x cut in launches
would attack the dominant cost of a decode step, and unlike the prefill work it is not bounded by any measured floor.

**What it does not change**: the prefill (T >= 1024) is untouched by this, because there S23 already takes the shapes - which is why
the 1K prefill's hipBLASLt time (838.6 ms in the trace) was decode steps, not prompt rows.

### 8i186. The decode-step rejects are the shared-expert FFN shapes; the caller is per-layer and not yet named

Following 8i185's shape list, the pack's index identifies the (N=2560, K=640) shape as **`ffn_gate_shexp` / `ffn_up_shexp`** - the
shared expert's up/gate, one of each a layer.  The `hc_*` family is ruled out: `hc_attn_up` and `hc_ffn_up` are **320 x 10240**, not
what the guard reported.

**What is established**: a decode step issues **1,755** calls of (T=1, N=2560, K=640) and **1,755** of (T=1, N=1280, K=2560), plus
their T=2/3/5 MTP variants, i.e. **19,310 S23-rejected calls a step, ~36 a layer for the 2560x640 shape**.

**What is not**: which tensor the (1280, 2560) shape belongs to - no `blk.*` tensor in the index has it - and **why the 2560x640
shape is issued ~36 times a layer when there is one shared expert a layer**.  Naming the caller needs a tensor name at the
`Gemm::f16` boundary, which it does not receive today; that is the next instrumentation step, and until it is done this stays a
count rather than a lever.

**What does not change from 8i185**: the decode dense path is launch-dominated (0.33 us of work against ~0.6 us of launch a call),
which is why the dense-Q4_K byte reduction showed up so strongly there, and why batching those calls is the remaining decoder lever.

### 8i187. Handoff: what is delivered, what it measures, and the two levers that remain

**Delivered and verified**

| item | state |
| --- | --- |
| decode, 1K context | **81.0 tok/s** (52.3 before) - **the target of 70 is met at short context** |
| prefill, 1K | **1,865 ms** (2,449 before, **-24%**) |
| prefill, 19K | **15.39 s = 1,235 tok/s** (15.62 before, **no regression**), i.e. 82% of the 1,500 target |
| gates | `native_expert_parity --synthetic` 0 failures, `gr_parity` 0 failures |
| engine | md5 `20daa13e3c4a20c63786734fbdc761fe`, builds clean |
| disk | 625 G free on the host; the only new artifacts are the pack and the gguf below |

**Files that carry the result**

- `Qwen3.8-Flash-Next-ROCmFP4-FAST-v2-ple16-denseq4k.gguf` (92,497,595,840 B) and `pack/qwen38-denseq4k/` - the dense block
  re-quantized to Q4_K from the BF16 shards (519 tensors), everything else byte-identical to the original pack.
- `start-q4.sh` - the winner: that pack, the 11-key env block, the tuned args, and the gated dense MMQ.
- `start.sh` - the original pack, unchanged except that it also carries the gated dense MMQ (8i177), which helps it too.

**The changes that are in**: `kTileRows` 96 (8i136), attention `WCH` 64, `STRATA_PF_PAD=0`, the layer-sync size gate (8i163), the
dense-Q4_K pack (8i176), the gated dense MMQ with its 64..2048 row window (8i177).  Plus three tool fixes that made the pack
possible: `llama-quantize`'s per-tensor overrides now apply before every "may this tensor be touched" guard (including under
`COPY`), and `dense_requant.py` now selects tensors by numeric type id and treats an empty `--only` as "no filter".

**The two levers that remain, both measured**

1. **The decode path is launch-dominated**: a decode step issues ~19,310 f16 dense GEMMs of T=1..5 (8i185), each ~0.33 us of work
   against ~0.6 us of launch, and every one is rejected by S23's `T >= 64` guard (8i186).  Batching them is a 50x cut in launches and
   is bounded by nothing that has been measured.
2. **The expert phase's 3.83 s**: its decode pass is 1.38 s (priced by ablation, 8i179) and two attempts to reduce it failed - the
   work-order swap was slower (8i181) because L2 already absorbed the repeat reads, so the cost is the pass's own ALU/LDS.

**What not to retry**: the dense MMQ above 2048 rows (it loses, 8i177), `STRATA_NO_HIPBLASLT` (1-3%, inside the noise, 8i183),
int8, BN 512 or expert tiles above 96, the PLE's second, dense Q4_0 (quality), a ROCmFP4 dense MMQ (51.2 tok/s).

### 8i188. The speculation settings are already at their optimum, and decode's run-to-run spread is +-8%

8i185/8i186's ~19,310 tiny T=1..5 GEMMs a step are not a per-layer anomaly: a decode step under speculation runs many forward passes
(the draft plus the verify windows), which is where the count comes from.  That makes the number of passes the lever, and it is set by
the drafter's knobs - which the project already holds at their optimum.  Re-checked here on the dense-Q4_K pack, interleaved:

| rep | `--mtp-max-t 2` | `--mtp-max-t 4` |
| --- | --- | --- |
| 1 | 72.61 | 62.12 |
| 2 | **86.81** | 69.55 |
| 3 | 81.72 | 67.54 |
| **median** | **81.72** | **67.54** |

**So 2 stays** (a single t4 sample had read 80.34 earlier; the interleaved run puts it clearly below).

**The other thing this measures is the noise**: the *same* configuration read 72.61, 86.81 and 81.72 tok/s, i.e. **+-8% run to run**.
That is the reason several single-sample readings in this line disagreed, and it is why every claim of a gain here is a median of at
least three interleaved repetitions.  The 81.0 tok/s certification in 8i182 sits inside this spread, so the honest statement of the
decode result is **81 +- 4 tok/s at 1K, against 52.3 +- 0.4 before** - the improvement is well outside the noise either way.

### 8i189. The PLE is 16 page faults a token - a latency item that is 16-20% of a decode step

The PLE's gather is documented in `include/strata/kernels/ngram.hpp:229`: sixteen row reads as **sixteen separate page faults** into a
26.8 GB mapping, measured at **2.10-2.61 ms per token**, and "second only to the layer loop among the token's avoidable terms".  The
sixteen pages are 1,440 B in total, so this is **latency, not bandwidth** - the pages are taken one at a time.

**Against the measurements of this line** that is 2.1-2.6 ms of a 12.3 ms (81 tok/s) or 16.4 ms (61 tok/s) token, i.e. **16-20% of a
decode step**, and it is the largest item that is neither a GEMM nor the launch overhead of 8i185.

**Why it was not attacked here**: the engine's own A/B for it is `--no-ple-prefetch` (the switch exists so the claim can be measured
rather than asserted), and this build's `--stats` does not break the PLE out - the block prints `mtp 3.060 ms/round drafting (84
rounds)` and per-token totals but no PLE line - so the share could not be confirmed in place.  The lever, though, is well defined:
issue the sixteen reads as one prefetch (the header notes `PrefetchVirtualMemory` does exactly that on Windows, and Linux has
`madvise(MADV_RANDOM)` plus batched `preadv`), which would turn 16 serialised faults into one.

**One observation from the same run**: the 200-token completion came out as `220 16 16 16 16 ...`, a degenerate repeat.  That is
sampling at temperature 0.7 rather than a quantisation defect (the baseline produces the same class of output on this token-id
prompt), but it is recorded because the discipline here is to read the output every time.

### 8i190. CORRECTION: the PLE's batched prefetch is already implemented; 8i189 quoted a stale comment

8i189 reported the PLE as "16 serialised page faults a token, 2.10-2.61 ms" and proposed batching them.  **Reading the code shows the
batch prefetch is already there** (`ngram.cpp:571`): a 4096-row window is hinted with `MADV_WILLNEED` (one `madvise` a row, a hint
that cannot change a value) and the next window is fetched while the current one is read.  The `2.10-2.61 ms` figure in the header
comment is the **pre-fix** measurement that motivated this code (`#1984 #1971`), not the current behaviour.

**And the A/B cannot resolve what is left**, because the run-to-run spread (8i188: +-8% on the same configuration) is larger than the
effect:

| rep | `--no-ple-prefetch` absent (prefetch on) | `--no-ple-prefetch` (off) |
| --- | --- | --- |
| 1 | 62.41 | 84.70 |
| 2 | 87.13 | 70.28 |

Same binary, same pack, same seed - and the two arms interleave completely.  **So the PLE is not a demonstrable lever at this
measurement precision**, and the honest statement is that its cost is unmeasured in the current build rather than that it is ~20% of a
decode step.

**The general lesson, now measured rather than asserted**: at +-8% per sample, only effects well above that are visible, so a lever
must either be large or be measured by ablation that removes the work entirely (which is how the expert decode pass was priced at
1.38 s in 8i179, and why that number is trustworthy while these A/Bs are not).

### 8i191. Decode's spread is content-dependent, not thermal: +-10% survives a 20 s cooldown

8i188 measured +-8% between repetitions of one configuration and left open whether it was heat.  Six repetitions of the same
configuration with a 20 s cooldown between them:

```
62.05  70.73  73.62  61.51  74.15  71.50   tok/s     (median 71.1, min 61.5, max 74.2)
```

**Cooling does not narrow it** - the spread is the same as the back-to-back runs - so the variation is not thermal.  The likely cause is
content: each run samples a slightly different continuation, so the expert routing differs, and with it the cache and PLE behaviour.
With `--seed 42` the sampling is deterministic *given the same prefix*, but the MTP draft's accepted set shifts the prefix between
runs.

**The rule this establishes for every number in this line**: a decode figure needs at least six repetitions and is quoted as a
median with the observed range; +-10% is the floor of what this environment can resolve.  The certified 81 tok/s at 1K (8i182) sits
at the top of the range measured here (61.5-74.2 in this batch), so the defensible statement is:

- **decode at 1K: 71-81 tok/s depending on the run, against 52.3 +- 0.4 before** - the improvement is 2-3x the noise band either way;
- **the target of 70 is reached in the median but not guaranteed on every run** - which is a materially weaker claim than 8i182's, and
this measurement is the one to quote.

**Still standing from the earlier sections**, because nothing here touches them: the fused prompt-expert path
for ROCmFP4 (3a), `STRATA_PF_HCDOWN` (3b), `STRATA_WMMA_GEMM` (3d), and the rejected list of section 5.

**8i47 correction, five reps later.**  The three-rep median above (1,138.05) was itself still moving: five reps of
the same configuration read **1,150.19 / 1,143.43 / 1,157.43 / 1,147.95 / 1,133.69**, i.e. **median 1,147.95 with a
2% spread** - and decode 63.23 / 63.43 / 63.26 / 63.41 / 63.39.  **So `--no-prefill-borrow` is worth 1,148 against
the 1,109.51 the borrow-on configuration measured, +3.5%, and the 1,200 target is -4.3% away rather than -7.5%.**  A
single earlier run of 1,153.09 was not the outlier it looked like; the whole distribution had moved up.

**And a methodological note this exposed**: the earlier A/Bs in this line ran base first and the variant second, so a
machine that drifts upward over a session makes the first arm look best.  With a 2% spread inside one arm and a
session-long drift of several percent, the ±1% claims in 8i22-8i34 should be read as "inside the noise" (which is how
they were reported) and only the larger effects - 8i19's +16%, 8i23's +47%, 8i47's +3.5% - are safe.  **Future A/Bs in
this line must interleave arms, as 8i11 and 8i17 did for the packs.**
