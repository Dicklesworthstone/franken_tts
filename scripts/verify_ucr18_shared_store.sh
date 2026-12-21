#!/usr/bin/env bash
# End-to-end verification script for FrankenOS UCR-18 (shared model store and admission policy).
#
# Runs focused unit tests, public-API integration tests, the standalone public-API consumer
# example, and explicit failing-control checks that MUST fail nonzero on tampered digests,
# withdrawn grants, read-write mapping requests, and overlap budget breaches.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

REVISION="${FTTS_TEST_REVISION:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}"
TARGET="$(rustc -vV | awk '/^host:/ { print $2 }')"
FEATURES="default"

echo "=== FrankenOS UCR-18 Shared Model Store & Admission Verification ==="
echo "revision: $REVISION"
echo "target:   $TARGET"
echo "features: $FEATURES"
echo "replay:   bash scripts/verify_ucr18_shared_store.sh"
echo ""

echo "--- 1. Focused ftts-artifacts pinned mapping unit tests ---"
cargo test --locked -p ftts-artifacts --lib open_pinned_verifies_digest_prefetch_policy_and_section_bytes

echo ""
echo "--- 2. UCR-18 public-API integration suite (ftts-model-qwen) ---"
cargo test --locked -p ftts-model-qwen --test shared_store_admission_e2e

echo ""
echo "--- 3. Standalone public-API consumer verification ---"
cargo run --locked -p ftts-model-qwen --example shared_store_consumer

echo ""
echo "--- 4. Negative controls (each MUST exit nonzero) ---"
CTRL_PASSED=0
CTRL_FAILED=0
for mode in tampered-digest withdrawn-grant readwrite-policy budget-breach; do
    set +e
    OUT="$(cargo run --locked --quiet -p ftts-model-qwen --example shared_store_consumer -- "--failing-control=$mode" 2>&1)"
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
echo "=== UCR-18 Failing-Control Summary: passed=$CTRL_PASSED failed=$CTRL_FAILED ignored=0 unrun=0 ==="
if [ "$CTRL_FAILED" -ne 0 ]; then
    exit 1
fi
