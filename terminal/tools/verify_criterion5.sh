#!/bin/bash
# Criterion (5), corrected (findings 8bk, 8bl): every adopted change keeps the greedy token stream
# byte-identical, native_expert_parity has 0 failures, and hip_prefill_mmq_parity's rel_l2 does not regress.
#
# TWO OF THE THREE GATES USED TO PASS WITHOUT COVERING WHAT SHIPS, and both were found by reading what
# they print rather than what they document:
#   * hip_prefill_mmq_parity's K-quant cases are behind a RUNTIME supported() check, not an #ifdef, so with
#     STRATA_MMQ_KQ unset it skips Q4_K/Q5_K/Q6_K/Q5_1 and still prints "MMQ parity screen passed".  Q4_K is
#     the type this pack's experts use for gate/up.  Run it with STRATA_MMQ_KQ=1.
#   * native_expert_parity resolves --synthetic type names by scanning every registered ggml type, so the
#     shipping pair is nameable - and a non-shipping pair (q4_K/q2_0) passes just as green as the real one
#     (q4_K/q4_0_rocmfp4_fast).  The blob size is the tell: 2,713,600 against 2,304,000.
#
# Usage: tools/verify_criterion5.sh [BUILD_DIR] [TOKENS_FILE] [PACK_ARGS...]
#   BUILD_DIR   defaults to build (the binaries and the source tree are the caller's business)
#   TOKENS_FILE defaults to data/prompt-real-8192.txt
# Everything after that is passed to `strata generate` (pack, native, mtp, ...), so the gate runs on the
# same configuration as the build under test.
set -u
BUILD="${1:-build}"; shift || true
TOKENS="${1:-data/prompt-real-8192.txt}"; shift || true
: "${LD_LIBRARY_PATH:=/opt/rocm/core-10.0/lib:/opt/rocm/core-10.0/lib/rocm_sysdeps/lib}"
export LD_LIBRARY_PATH

# The production prefill path (the bench configs' env block).  WITHOUT THESE THE TOKEN STREAM DIFFERS, and
# it differs in a way that looks like a real regression: the first run of this script without them produced
# "26 279 11807 55 17 7346 513 2612 9884 519 553 1510 ..." where the record has "8 694 5605 26808 1070 13
# 1510 ..." - different prefixes that converge, i.e. a different prefill path, not a different model.  Set
# them to the configuration you are verifying, or gate 1 compares two different engines.
: "${STRATA_PF_FUSED:=1}"
: "${STRATA_PF_FUSED_KQ:=1}"
: "${STRATA_PF_FUSED_FPX:=1}"
: "${STRATA_PF_GEMM:=1}"
: "${STRATA_HIP_WMMA:=1}"
: "${STRATA_HC_UPMIX:=1}"
: "${STRATA_PF_HCDOWN:=1}"
: "${STRATA_WMMA_GEMM:=1}"
export STRATA_PF_FUSED STRATA_PF_FUSED_KQ STRATA_PF_FUSED_FPX STRATA_PF_GEMM
export STRATA_HIP_WMMA STRATA_HC_UPMIX STRATA_PF_HCDOWN STRATA_WMMA_GEMM

fail=0
echo "== criterion (5) =="
echo "source HEAD : $(git log --oneline -1 2>/dev/null || echo '(not a git tree)')"
for b in strata native_expert_parity hip_prefill_mmq_parity; do
    [ -x "$BUILD/$b" ] && echo "$(printf '%-22s' "$b") $(md5sum "$BUILD/$b" | cut -c1-16)"
done

echo
echo "-- gate 1: greedy tokens, twice (the two runs must match each other; compare them to your record) --"
for r in 1 2; do
    "$BUILD/strata" "$@" --tokens-file "$TOKENS" --max-new 32 2>/dev/null | grep -a "^output" | sed "s/^/run$r:/"
done
echo "   compare run1 to run2 first: they must match whatever the flags.  Then compare them to your own"
echo "   record of the same invocation - a difference there means the flags or the env changed the path, not"
echo "   necessarily that anything regressed (see the env block above)." 
echo
echo "-- gate 2: native_expert_parity on the SHIPPING pair (q4_K=12 gate/up, q4_0_rocmfp4_fast=101 down) --"
"$BUILD/native_expert_parity" --synthetic q4_K/q4_0_rocmfp4_fast 2>&1 | grep -E "width invariance|gate rows|decode-once|GPU dequant|blob|failures" || fail=1
echo "   the blob must read 2713600; 2304000 means a non-shipping down type was named"

echo
echo "-- gate 3: hip_prefill_mmq_parity WITH STRATA_MMQ_KQ=1 (without it Q4_K is skipped, not failed) --"
( cd "$BUILD" && STRATA_MMQ_KQ=1 ./hip_prefill_mmq_parity 2>&1 | grep -E "Q4_K|Q5_K|Q6_K|Q5_1|passed|FAIL" ) || fail=1
echo "   a 'skipped: not built (STRATA_MMQ_KQUANTS off?)' here means the runtime gate is off, not the build"

echo
echo "== done (fail=$fail) =="
exit $fail
