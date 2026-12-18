#!/bin/bash
# Phase 23: the integrated v0.6.0-tp engine (TRL head v4) end to end on the frozen TechPort TEST set, USGS E and USGS F.
# Purpose: integration parity with the offline TEST_RESULT.json predictions (no selection is done on these results).
# Log: /root/p23/run_v060.log. Every set is attempted; a failed run or copy is logged as "harness <set> exit N" or
# "copy <set> failed" (run_rep.sh refuses to start on either). Ends with P23_V060_DONE; exit 0 only when no step failed.
set -uo pipefail
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'; cd "$K" || { echo "P23_V060_FAILED: cannot cd"; exit 1; }
PY=${PY:-/root/apctt-env/base/bin/python}; PKG=candidates/stage1_v060_tp
O=${V060_RUN_DIR:-/root/p23/v060}; R=${V060_RECEIPT_DIR:-receipts/phase23/v060}
mkdir -p "$O" "$R" || { echo "P23_V060_FAILED: cannot create $O or $R"; exit 1; }
export APCTT_MODEL_STORE=/root/models
step() { echo "== $(date -u +%FT%TZ) $*"; }
failed=0
for pair in "test:build/phase23/requests_test" "e:build/phase20/requests_e" "f:build/phase21/full/requests_f"; do
  name=${pair%%:*}; req=${pair#*:}
  step "v060 on $name"
  $PY scripts/phase20/harness_run.py "$PKG" "$req" "$O/$name" --vram-gb 8 > "$O/$name.log" 2>&1; rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "harness $name exit $rc"; failed=$((failed + 1)); continue
  fi
  if ! { mkdir -p "$R/$name" && cp "$O/$name"/*.json "$R/$name/" && cp "$O/$name.log" "$R/"; }; then
    echo "copy $name failed"; failed=$((failed + 1))
  fi
done
step "P23_V060_DONE failed_steps=$failed"
[ "$failed" -eq 0 ]
