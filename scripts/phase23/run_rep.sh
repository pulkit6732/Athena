#!/bin/bash
# Phase 23 replication: shipped 0.5.7 and integrated 0.6.0-tp, each once, on the fresh frozen set build/phase23/requests_rep.
# One GPU job at a time: waits (at most WAIT_LIMIT seconds) for run_v060.sh, then checks that run's outcome before starting.
# Log: /root/p23/run_rep.log; ends with P23_REP_DONE (exit 0) or P23_REP_FAILED: <reason> (exit 1).
set -uo pipefail
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'
PY=/root/apctt-env/base/bin/python; O=/root/p23/rep; R=receipts/phase23/rep
V060_LOG=${V060_LOG:-/root/p23/run_v060.log}; V060_OUT=${V060_OUT:-/root/p23/v060}
V060_EXPECTED=206   # 168 TechPort test + 16 USGS E + 22 USGS F
WAIT_LIMIT=${WAIT_LIMIT:-21600}
step() { echo "== $(date -u +%FT%TZ) $*"; }
fail() { echo "P23_REP_FAILED: $*"; exit 1; }
cd "$K" || fail "cannot cd to the kit"
mkdir -p "$O" "$R" || fail "cannot create $O or $R"
export APCTT_MODEL_STORE=/root/models

waited=0
until grep -q P23_V060_DONE "$V060_LOG" 2>/dev/null; do
  [ "$waited" -ge "$WAIT_LIMIT" ] && fail "run_v060.sh did not finish within $WAIT_LIMIT s"
  sleep 60; waited=$((waited + 60))
done
grep -Eq '^(harness .* exit|copy .* failed)' "$V060_LOG" && fail "run_v060.sh reported a failed step: $(grep -E '^(harness|copy)' "$V060_LOG" | tr '\n' ' ')"
got=0
for sub in test e f; do got=$((got + $(find "$V060_OUT/$sub" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l))); done
[ "$got" -ge "$V060_EXPECTED" ] || fail "run_v060.sh left $got of $V060_EXPECTED case files"
step "run_v060 checked: $got case files"

for pair in "v060:candidates/stage1_v060_tp" "base:candidates/stage1_v057_consensus"; do
  name=${pair%%:*}; pkg=${pair#*:}
  step "$name on replication"
  $PY scripts/phase20/harness_run.py "$pkg" build/phase23/requests_rep "$O/$name" --vram-gb 8 > "$O/$name.log" 2>&1 \
    || fail "harness_run $name exited $? (see $O/$name.log)"
  mkdir -p "$R/$name" || fail "cannot create $R/$name"
  cp "$O/$name"/*.json "$R/$name/" || fail "cannot copy $name results to $R/$name"
  cp "$O/$name.log" "$R/" || fail "cannot copy $name.log"
done
step "P23_REP_DONE"
