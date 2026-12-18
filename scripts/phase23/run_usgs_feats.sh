#!/bin/bash
# Phase 23: Qwen3-1.7B hidden states for the USGS report pool (training) and unseen batches E and F (evaluation only).
set -uo pipefail
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'; cd "$K" || { echo "P23_USGS_FEATS_FAILED: cannot cd"; exit 1; }
PY=/root/apctt-env/base/bin/python; PKG=candidates/stage1_v057_consensus; O=/root/p23
mkdir -p "$O"; export APCTT_MODEL_STORE=/root/models
echo "== $(date -u +%FT%TZ) usgs pool"
$PY scripts/phase23/tp_features.py "$PKG" receipts/phase20/harness_s21.json build/phase21/full/harness_s21 "$O/feat_usgs.npz" --kind orig 2>&1 | tail -3
echo "== $(date -u +%FT%TZ) batch E"
$PY scripts/phase23/tp_features.py "$PKG" receipts/phase20/batch_e_protocol.json build/phase20/requests_e "$O/feat_e.npz" 2>&1 | tail -2
echo "== $(date -u +%FT%TZ) batch F"
$PY scripts/phase23/tp_features.py "$PKG" receipts/phase20/batch_f_protocol.json build/phase21/full/requests_f "$O/feat_f.npz" 2>&1 | tail -2
echo "== $(date -u +%FT%TZ) P23_USGS_FEATS_DONE"
