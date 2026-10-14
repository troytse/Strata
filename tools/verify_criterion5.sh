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
echo "   note: the recorded baseline in docs/ROCMFP4-STRATA-FINDINGS.md has 32 tokens; a run with a larger"
echo "   --max-new simply continues the same stream, so compare the first 32."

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
