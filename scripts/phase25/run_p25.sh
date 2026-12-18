#!/bin/bash
# Phase 25 GPU pipeline (receipts/phase25/PLAN.md). Step 1: shipped 0.5.7 engine on T25, H25, NTRS, PEER, then Qwen3-4B digit
# features and summary text for each. Steps 2-3 (v6 CV choice on training rows, single evaluation) run only when step 1 had no
# failure. Log: /root/p25/run_p25.log. Every step-1 item is attempted; a failure is logged "FAILED <step> exit N".
# Ends with P25_DONE failed_steps=0 (exit 0) or P25_FAILED: <reason> (exit 1).
set -uo pipefail
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'; cd "$K" || { echo "P25_FAILED: cannot cd"; exit 1; }
PY=${PY:-/root/apctt-env/base/bin/python}; O=${P25_RUN_DIR:-/root/p25}; R=${P25_RECEIPT_DIR:-receipts/phase25}
M=qwen3-4b-instruct-2507-nf4; BASE=candidates/stage1_v057_consensus
mkdir -p "$O/4b" "$R" || { echo "P25_FAILED: cannot create $O or $R"; exit 1; }
export APCTT_MODEL_STORE=/root/models PYTHONWARNINGS=ignore
failed=0
step() { echo "== $(date -u +%FT%TZ) $STEP"; "$@"; rc=$?; [ "$rc" -eq 0 ] || { echo "FAILED $STEP exit $rc"; failed=$((failed + 1)); }; }
engine() {  # engine <split>
  $PY scripts/phase20/harness_run.py "$BASE" "build/phase25/requests_$1" "$O/base_$1" --vram-gb 8 > "$O/base_$1.log" 2>&1 \
    && mkdir -p "$R/base_$1" && cp "$O/base_$1"/*.json "$R/base_$1/" && cp "$O/base_$1.log" "$R/"
}
for s in t25 ntrs h25 peer; do
  [ -f "$R/${s}_protocol.json" ] || { echo "P25_FAILED: missing $R/${s}_protocol.json"; exit 1; }
  STEP=base_$s; step engine "$s"
  STEP=feat_$s; step $PY scripts/phase23/tp_features.py "$BASE" "$R/${s}_protocol.json" "build/phase25/requests_$s" "$O/4b/feat_$s.npz" --model $M
  STEP=text_$s; step $PY scripts/phase23/tp_text.py "$BASE" "$R/${s}_protocol.json" "build/phase25/requests_$s" "$O/text_$s.json"
done
[ "$failed" -eq 0 ] || { echo "P25_FAILED: $failed step-1 items failed; no fit, no evaluation"; exit 1; }
STEP=fit_v6; echo "== $(date -u +%FT%TZ) $STEP"
$PY -u scripts/phase25/p25_fit.py /root/p23/4b /root/p23 /root/p24/4b /root/p24 "$O/4b" "$O" "$R/fit_v6.json" > "$O/fit_v6.log" 2>&1 \
  || { echo "P25_FAILED: p25_fit.py exited $? (see $O/fit_v6.log)"; exit 1; }
STEP=eval_v6; echo "== $(date -u +%FT%TZ) $STEP"
$PY -u scripts/phase25/p25_eval.py /root/p23/4b /root/p23 /root/p24/4b /root/p24 "$O/4b" "$O" "$R/EVAL_V6.json" > "$O/eval_v6.log" 2>&1 \
  || { echo "P25_FAILED: p25_eval.py exited $? (see $O/eval_v6.log)"; exit 1; }
cp "$O/fit_v6.log" "$O/eval_v6.log" "$R/" || { echo "P25_FAILED: cannot copy logs to $R"; exit 1; }
echo "== $(date -u +%FT%TZ) P25_DONE failed_steps=0"
