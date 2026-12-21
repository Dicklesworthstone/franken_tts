#!/usr/bin/env bash
# End-to-end verification and certification script for FrankenOS audit #17:
# sustained synthesis, first-audio latency, slow-consumer backpressure isolation,
# idle vs contended worker grants (1, 2, 4), cancellation during continuous batching,
# and negative failing-control checks.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

REVISION="${FTTS_TEST_REVISION:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}"
TARGET="$(rustc -vV | awk '/^host:/ { print $2 }')"
FEATURES="default"

echo "=== FrankenOS Audit #17: Sustained Synthesis & First-Audio Latency Certification ==="
echo "revision: $REVISION"
echo "target:   $TARGET"
echo "features: $FEATURES"
echo "replay:   bash scripts/verify_audit17_sustained_synthesis.sh"
echo ""

echo "--- 1. Scoped worker-grant kernel dispatch unit tests (default & --no-default-features) ---"
cargo test --locked -p ftts-kernels --lib scoped_executor_honors_worker_grants_bit_identically_and_joins_cleanly
cargo test --locked -p ftts-kernels --no-default-features --lib scoped_executor_honors_worker_grants_bit_identically_and_joins_cleanly

echo ""
echo "--- 2. Continuous-batching backpressure, geometric packet ramp & stage telemetry unit tests (ftts-core) ---"
cargo test --locked -p ftts-core --lib backpressure_isolates_slow_consumer_without_stalling_healthy_peers_or_losing_pcm
cargo test --locked -p ftts-core --lib backpressured_stream_cancellation_retires_cleanly_with_partial_telemetry
cargo test --locked -p ftts-core --lib geometric_packet_ramp_emits_1_2_4_schedule_without_changing_pcm

echo ""
echo "--- 3. Sustained synthesis certification integration tests (--release, ftts-model-qwen) ---"
cargo test --locked --release -p ftts-model-qwen --test sustained_synthesis_certification

echo ""
echo "--- 4. Standalone --release certification harness (cold/warm, routes, before/after, 1/2/4 workers idle vs contended, cancel) ---"
cargo run --locked --release -p ftts-model-qwen --example certify_sustained_synthesis

echo ""
echo "--- 5. Negative controls (each MUST exit nonzero) ---"
CTRL_PASSED=0
CTRL_FAILED=0
for mode in underrun-gate worker-budget pcm-divergence; do
    set +e
    OUT="$(cargo run --locked --release --quiet -p ftts-model-qwen --example certify_sustained_synthesis -- "--failing-control=$mode" 2>&1)"
    RC=$?
    set -e
    if [ "$RC" -ne 0 ]; then
        echo "[PASS] failing-control=$mode exited nonzero (rc=$RC): $OUT"
        CTRL_PASSED=$((CTRL_PASSED + 1))
    else
        echo "[FAIL] failing-control=$mode unexpectedly succeeded (rc=0): $OUT" >&2
        CTRL_FAILED=$((CTRL_FAILED + 1))
    fi
done

echo ""
echo "=== Audit #17 Failing-Control Summary: passed=$CTRL_PASSED failed=$CTRL_FAILED ignored=0 unrun=0 ==="
if [ "$CTRL_FAILED" -ne 0 ]; then
    exit 1
fi
