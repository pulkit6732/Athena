"""One-page Stage-1 qualification summary of a package from harness_run.py output folders (GPU and CPU-only runs).

Run: python qualify_summary.py GPU_RUN_DIR CPU_RUN_DIR
Prints: cases, failed, output issues, network attempts, seconds (median / max vs 180), peak CUDA allocated / reserved (max vs 7.0 GiB).
"""
import json, statistics as st, sys
from pathlib import Path

LIMIT_S, LIMIT_GIB = 180., 7.0


def rows(folder):
    out = []
    for f in sorted(Path(folder).glob('*.json')):
        try:
            out.append(json.loads(f.read_text(encoding='utf-8'))['row'])
        except (OSError, ValueError, KeyError) as e:
            raise SystemExit(f'cannot read {f}: {e}')
    return out


def line(tag, rs):
    if not rs:
        return f'{tag}: no results'
    secs = [r['seconds'] for r in rs]; alloc = [r.get('peak_alloc_gib') or 0 for r in rs]; res = [r.get('peak_reserved_gib') or 0 for r in rs]
    worst = max(rs, key=lambda r: r.get('peak_reserved_gib') or 0)
    return (f"{tag}: cases {len(rs)} | failed {sum(r['status'] == 'failed' for r in rs)} | issues {sum(r.get('issues') or 0 for r in rs)} | "
            f"network {sum(r.get('network_attempts') or 0 for r in rs)} | seconds median {st.median(secs):.1f} max {max(secs):.1f} "
            f"({'OK' if max(secs) < LIMIT_S else 'OVER'} vs {LIMIT_S:.0f}) | peak alloc max {max(alloc):.2f} GiB, reserved max {max(res):.2f} GiB "
            f"({'OK' if max(res) <= LIMIT_GIB else 'OVER'} vs {LIMIT_GIB} GiB; worst {worst['name']})")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: qualify_summary.py GPU_RUN_DIR CPU_RUN_DIR')
    print(line('GPU (8 GiB cap)', rows(sys.argv[1])))
    print(line('CPU only', rows(sys.argv[2])))
