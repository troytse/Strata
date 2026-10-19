# Production performance configuration (measured, gfx1151)

The settings below are the ones every number in `PEERLINE-STRATA.md` / `ROCMFP4-STRATA-FINDINGS.md` sections 8i88-8i129 was
measured with, on the locked AGENT pack (111 gate/up + 104 down, 3.32 BPW) and the shared PLE (`Q3_0_ROCMFPX`).  They are set in
the build container image (`build-bridge/build-Containerfile`), so a container started from that image inherits them.

## Environment

```sh
STRATA_PF_FUSED=1 STRATA_PF_FUSED_KQ=1 STRATA_PF_FUSED_FPX=1 STRATA_PF_FUSED_FPX3=1
STRATA_PF_FUSED_NATIVE=1 STRATA_PF_FUSED_TILE=128 STRATA_PF_OCC=2
STRATA_PF_GEMM=1 STRATA_PF_HCDOWN=1
STRATA_HIP_WMMA=1 STRATA_WMMA_GEMM=1 STRATA_HC_UPMIX=1 STRATA_HC_Q8=1
```

Deliberately **not** set: `STRATA_MMVQ_MULTI_EXACT=0` (equal within noise), `STRATA_PF_FUSED_F16=1` (1,120.79 against 1,131.61
tok/s), any `STRATA_NW_ROWS` override (32/64/96/192 all flat or worse), `STRATA_Q2FPX_GENERIC=1` (diagnostics only).

## Command line

The measurement regime, as used for every result:

```sh
strata --pack <pack> --native <model.gguf> --ple-gguf <ple.gguf> --ple-io mmap \
       --mmap-experts --expert-profile data/expert-profile.bin --expert-cache 24576 --expert-cache-per-layer \
       --adapt-min-gain 25 --mtp <mtp-dir> --mtp-hnorm stream --mtp-draft-vocab data/draft_vocab.bin \
       --lookup-chain 3 --spec 4 --mtp-max-t 2 --spec-min-p 0.10 --kv int8 --max-context 32768 --prefill 32768 \
       --tokens-file <prompt> --max-new N --no-prefill-borrow --temperature 0.7 --top-p 0.9 --seed 42
```

## The one trap that invalidates measurements

**`--temperature` alone does not sample.** `src/program/generate.cpp` defaults `greedy = true` and only `--seed` clears it
(`:1926`).  Without a seed the engine never prints its `sampling temperature=...` banner, the model degenerates into a
repetition loop (five distinct tokens in the first sixty in the observed runs), the drafter accepts everything (acceptance
1.000) and the tok/s is the speed of a loop.  **Always pass a seed and check for the banner**; a healthy run shows acceptance
in 0.8-0.95 and ten or more distinct tokens in the first sixty.

## What the numbers are, and what they are not

| side | measured | physical ceiling | at |
| --- | --- | --- | --- |
| decode | 58.2 tok/s | 62 tok/s (3.12 GB a token over a measured 193 GB/s) | **94%** |
| prefill | 1,132-1,150 tok/s | 4,070 tok/s (0.246 ms a token of int8 DP4A) | **30%** |

The decode figure is at its memory roofline: 1.78 GB of dense projections plus 1.34 GB of routed experts a token, with
`STRATA_PF_FUSED_REPORT` confirming `experts streamed 0, resident 24576` (all in the device expert cache).

The prefill figure is uniformly about 30% of the int8 peak - the routed experts are 30% of its time and run at 30%, and the
attention/dense half runs its matmuls in **F16 by pack design** (non-expert tensors: F32 388, F16 365, Q2_0 136 + Q3_0 136,
BF16 24).  Going further needs either a different pack (int8 attention) or a different GEMM engine; the kernel-level levers are
exhausted and enumerated in findings 8i119-8i129.
