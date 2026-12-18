#!/bin/bash
# Phase 24: candidate 0.7.0-desc (v5 weights) end to end on DTEST and the phase 23 replication set, for integration parity with
# the offline v5 predictions in receipts/phase24/EVAL_V5.json (no selection is done on these results).
# Log: /root/p24/run_v070.log. Every set is attempted; failures are logged "harness <set> exit N" / "copy <set> failed".
# Ends with P24_V070_DONE failed_steps=N; exit 0 only when no step failed.
set -uo pipefail
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'; cd "$K" || { echo "P24_V070_FAILED: cannot cd"; exit 1; }
PY=${PY:-/root/apctt-env/base/bin/python}; PKG=candidates/stage1_v070_desc
O=${V070_RUN_DIR:-/root/p24/v070}; R=${V070_RECEIPT_DIR:-receipts/phase24/v070}
mkdir -p "$O" "$R" || { echo "P24_V070_FAILED: cannot create $O or $R"; exit 1; }
export APCTT_MODEL_STORE=/root/models
step() { echo "== $(date -u +%FT%TZ) $*"; }
failed=0
for pair in "dtest:build/phase24/requests_dtest" "rep:build/phase23/requests_rep"; do
  name=${pair%%:*}; req=${pair#*:}
  step "v070 on $name"
  $PY scripts/phase20/harness_run.py "$PKG" "$req" "$O/$name" --vram-gb 8 > "$O/$name.log" 2>&1; rc=$?
  if [ "$rc" -ne 0 ]; then echo "harness $name exit $rc"; failed=$((failed + 1)); continue; fi
  if ! { mkdir -p "$R/$name" && cp "$O/$name"/*.json "$R/$name/" && cp "$O/$name.log" "$R/"; }; then
    echo "copy $name failed"; failed=$((failed + 1))
  fi
done
step "P24_V070_DONE failed_steps=$failed"
[ "$failed" -eq 0 ]
