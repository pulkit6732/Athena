#!/bin/bash
# Phase 23 baseline: the shipped engine (0.5.7 source) on the frozen TechPort TEST set first, then TRAIN, then hidden states.
# GPU, one job at a time. Log: /root/p23/run_baseline.log; ends with P23_BASELINE_DONE or P23_BASELINE_FAILED.
set -uo pipefail
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'; cd "$K" || { echo "P23_BASELINE_FAILED: cannot cd"; exit 1; }
PY=/root/apctt-env/base/bin/python; PKG=candidates/stage1_v057_consensus; O=/root/p23; R=receipts/phase23
mkdir -p "$O"
export APCTT_MODEL_STORE=/root/models
step() { echo "== $(date -u +%FT%TZ) $*"; }
step "engine on TEST"
$PY scripts/phase20/harness_run.py "$PKG" build/phase23/requests_test "$O/base_test" --vram-gb 8 > "$O/base_test.log" 2>&1 || echo "harness test exit $?"
mkdir -p "$R/base_test" && cp "$O"/base_test/*.json "$R/base_test/"
step "engine on TRAIN"
$PY scripts/phase20/harness_run.py "$PKG" build/phase23/requests_train "$O/base_train" --vram-gb 8 > "$O/base_train.log" 2>&1 || echo "harness train exit $?"
mkdir -p "$R/base_train" && cp "$O"/base_train/*.json "$R/base_train/"
step "hidden states TEST"
$PY scripts/phase23/tp_features.py "$PKG" "$R/tp_test_protocol.json" build/phase23/requests_test "$O/feat_test.npz" > "$O/feat_test.log" 2>&1 || echo "features test exit $?"
step "hidden states TRAIN"
$PY scripts/phase23/tp_features.py "$PKG" "$R/tp_train_protocol.json" build/phase23/requests_train "$O/feat_train.npz" > "$O/feat_train.log" 2>&1 || echo "features train exit $?"
cp "$O"/*.log "$R/" 2>/dev/null
step "P23_BASELINE_DONE"
