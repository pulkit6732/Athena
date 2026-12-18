#!/bin/bash
# Phase 24 GPU pipeline (PLAN.md): step 1 = shipped 0.5.7 and candidate 0.6.0-tp, unchanged, on DTEST; then the inputs a v5 head
# needs: shipped-engine run on DTRAIN (engine features), Qwen3-4B digit features and summary text for DTRAIN and DTEST.
# Log: /root/p24/run_p24.log. Every step is attempted; a failure is logged "FAILED <step> exit N".
# Ends with P24_DONE failed_steps=N; exit 0 only when no step failed.
set -uo pipefail
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'; cd "$K" || { echo "P24_FAILED: cannot cd"; exit 1; }
PY=${PY:-/root/apctt-env/base/bin/python}; O=${P24_RUN_DIR:-/root/p24}; R=${P24_RECEIPT_DIR:-receipts/phase24}
M=qwen3-4b-instruct-2507-nf4
BASE=candidates/stage1_v057_consensus; V060=candidates/stage1_v060_tp
mkdir -p "$O/4b" "$R" || { echo "P24_FAILED: cannot create $O or $R"; exit 1; }
export APCTT_MODEL_STORE=/root/models PYTHONWARNINGS=ignore
failed=0
step() { echo "== $(date -u +%FT%TZ) $1"; shift; "$@"; rc=$?; [ "$rc" -eq 0 ] || { echo "FAILED $STEP exit $rc"; failed=$((failed + 1)); }; }
engine() {  # engine <name> <package> <split>
  $PY scripts/phase20/harness_run.py "$2" "build/phase24/requests_$3" "$O/$1" --vram-gb 8 > "$O/$1.log" 2>&1 \
    && mkdir -p "$R/$1" && cp "$O/$1"/*.json "$R/$1/" && cp "$O/$1.log" "$R/"
}
STEP=v060_dtest;  step "$STEP" engine v060_dtest "$V060" dtest
STEP=base_dtest;  step "$STEP" engine base_dtest "$BASE" dtest
STEP=base_dtrain; step "$STEP" engine base_dtrain "$BASE" dtrain
for s in dtrain dtest; do
  STEP=feat_$s; step "$STEP" $PY scripts/phase23/tp_features.py "$BASE" "$R/desc_${s}_protocol.json" "build/phase24/requests_$s" "$O/4b/feat_$s.npz" --model $M
  STEP=text_$s; step "$STEP" $PY scripts/phase23/tp_text.py "$BASE" "$R/desc_${s}_protocol.json" "build/phase24/requests_$s" "$O/text_$s.json"
done
echo "== $(date -u +%FT%TZ) P24_DONE failed_steps=$failed"
[ "$failed" -eq 0 ]
