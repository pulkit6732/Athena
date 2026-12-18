#!/bin/bash
# Phase 24 steps 2-3 (PLAN.md), after run_p24.sh: replication-set features, then v5 CV choice (TRAIN only), then the single
# evaluation. Refuses to start unless run_p24.sh ended with failed_steps=0 (waits at most WAIT_LIMIT seconds).
# Log: /root/p24/run_p24b.log; ends with P24B_DONE (exit 0) or P24B_FAILED: <reason> (exit 1).
set -uo pipefail
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'
PY=${PY:-/root/apctt-env/base/bin/python}; O=${P24_RUN_DIR:-/root/p24}; R=${P24_RECEIPT_DIR:-receipts/phase24}
P24_LOG=${P24_LOG:-/root/p24/run_p24.log}; WAIT_LIMIT=${WAIT_LIMIT:-28800}
BASE=candidates/stage1_v057_consensus; M=qwen3-4b-instruct-2507-nf4
fail() { echo "P24B_FAILED: $*"; exit 1; }
step() { echo "== $(date -u +%FT%TZ) $*"; }
cd "$K" || fail "cannot cd to the kit"
export APCTT_MODEL_STORE=/root/models PYTHONWARNINGS=ignore
waited=0
until grep -q P24_DONE "$P24_LOG" 2>/dev/null; do
  [ "$waited" -ge "$WAIT_LIMIT" ] && fail "run_p24.sh did not finish within $WAIT_LIMIT s"
  sleep 60; waited=$((waited + 60))
done
grep -q 'P24_DONE failed_steps=0' "$P24_LOG" || fail "run_p24.sh had failed steps: $(grep -E '^FAILED' "$P24_LOG" | tr '\n' ' ')"
step "replication features"
$PY scripts/phase23/tp_features.py "$BASE" receipts/phase23/tp_rep_protocol.json build/phase23/requests_rep "$O/4b/feat_rep.npz" --model $M \
  > "$O/feat_rep.log" 2>&1 || fail "replication features exited $?"
$PY scripts/phase23/tp_text.py "$BASE" receipts/phase23/tp_rep_protocol.json build/phase23/requests_rep "$O/text_rep.json" \
  > "$O/text_rep.log" 2>&1 || fail "replication text exited $?"
step "v5 CV choice on TRAIN only"
$PY -u scripts/phase24/p24_fit.py /root/p23/4b /root/p23 "$O/4b" "$O" "$R/fit_v5.json" > "$O/fit_v5.log" 2>&1 \
  || fail "p24_fit.py exited $? (see $O/fit_v5.log)"
step "single evaluation"
$PY -u scripts/phase24/p24_eval.py /root/p23/4b /root/p23 "$O/4b" "$O" "$R/EVAL_V5.json" > "$O/eval_v5.log" 2>&1 \
  || fail "p24_eval.py exited $? (see $O/eval_v5.log)"
cp "$O/fit_v5.log" "$O/eval_v5.log" "$R/" || fail "cannot copy logs to $R"
step "P24B_DONE"
