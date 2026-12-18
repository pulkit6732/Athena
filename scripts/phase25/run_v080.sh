#!/bin/bash
# Phase 25: export v6 into candidates/stage1_v080, then run that candidate end to end on H25 and PEER for integration parity with
# the offline v6 predictions in receipts/phase25/EVAL_V6.json (no selection is done on these results).
# Log: /root/p25/run_v080.log. Ends with P25_V080_DONE failed_steps=0 (exit 0) or P25_V080_FAILED: <reason> / failed_steps=N.
set -uo pipefail
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'; cd "$K" || { echo "P25_V080_FAILED: cannot cd"; exit 1; }
PY=${PY:-/root/apctt-env/base/bin/python}; PKG=candidates/stage1_v080
O=${V080_RUN_DIR:-/root/p25/v080}; R=${V080_RECEIPT_DIR:-receipts/phase25/v080}
mkdir -p "$O" "$R" || { echo "P25_V080_FAILED: cannot create $O or $R"; exit 1; }
export APCTT_MODEL_STORE=/root/models PYTHONWARNINGS=ignore
step() { echo "== $(date -u +%FT%TZ) $*"; }
step "export v6"
$PY -u scripts/phase25/p25_export.py /root/p23/4b /root/p23 /root/p24/4b /root/p24 /root/p25/4b /root/p25 \
  || { echo "P25_V080_FAILED: p25_export.py exited $?"; exit 1; }
failed=0
for name in h25 peer; do
  step "v080 on $name"
  $PY scripts/phase20/harness_run.py "$PKG" "build/phase25/requests_$name" "$O/$name" --vram-gb 8 > "$O/$name.log" 2>&1; rc=$?
  if [ "$rc" -ne 0 ]; then echo "harness $name exit $rc"; failed=$((failed + 1)); continue; fi
  if ! { mkdir -p "$R/$name" && cp "$O/$name"/*.json "$R/$name/" && cp "$O/$name.log" "$R/"; }; then
    echo "copy $name failed"; failed=$((failed + 1))
  fi
done
step "P25_V080_DONE failed_steps=$failed"
[ "$failed" -eq 0 ]
