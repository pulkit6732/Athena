#!/bin/bash
# Phase 23 smoke: run the engine on named requests and print each row. Usage: smoke.sh PKG REQ_DIR OUT_DIR NAME...
K='/mnt/d/ATHENA (IIT BOMBAY)/WORK_050_CUDA'; cd "$K" || exit 1
PKG=$1; REQ=$2; OUT=$3; shift 3
mkdir -p "$OUT"; printf '%s\n' "$@" > "$OUT.names"
APCTT_MODEL_STORE=/root/models timeout 1800 /root/apctt-env/base/bin/python scripts/phase20/harness_run.py "$PKG" "$REQ" "$OUT" --vram-gb 8 --only "$OUT.names" 2>&1 | tail -3
for n in "$@"; do
  /root/apctt-env/base/bin/python - "$OUT/$n.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError) as e:
    print(sys.argv[1], 'unreadable', e); sys.exit(0)
r = d['row']; pol = (d.get('result') or {}).get('policy') or (d.get('diag') or {})
print(r['name'], r['status'], 'TRL', r['predicted_trl'], 'sec', r['seconds'], 'route', (d.get('diag') or {}).get('route'))
PY
done
