#!/bin/bash
# Phase 23: Qwen3-4B (nf4) hidden states for every set, written to /root/p23/4b/ with the same file names as the 1.7B features.
set -uo pipefail
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'; cd "$K" || { echo "P23_4B_FAILED: cannot cd"; exit 1; }
PY=/root/apctt-env/base/bin/python; PKG=candidates/stage1_v057_consensus; O=/root/p23/4b; M=qwen3-4b-instruct-2507-nf4
mkdir -p "$O"; export APCTT_MODEL_STORE=/root/models PYTHONWARNINGS=ignore
run() { echo "== $(date -u +%FT%TZ) $1"; $PY scripts/phase23/tp_features.py "$PKG" "$2" "$3" "$O/$1.npz" --model $M $4 2>&1 | grep -E '^wrote|Error|error' | tail -2; }
run feat_test receipts/phase23/tp_test_protocol.json build/phase23/requests_test ""
run feat_train receipts/phase23/tp_train_protocol.json build/phase23/requests_train ""
run feat_usgs receipts/phase20/harness_s21.json build/phase21/full/harness_s21 "--kind orig"
run feat_e receipts/phase20/batch_e_protocol.json build/phase20/requests_e ""
run feat_f receipts/phase20/batch_f_protocol.json build/phase21/full/requests_f ""
echo "== $(date -u +%FT%TZ) P23_4B_DONE"
