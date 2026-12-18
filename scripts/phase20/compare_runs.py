"""Paired comparison of two harness_run.py result folders on the same cases (regression gate).

Run: python compare_runs.py BASE_DIR NEW_DIR [--labels PROTOCOL.json ...]
Prints: cases in both, failed / output issues / network per side, every case whose status or TRL changed (with label when known),
LLM-stage use (readiness probes + layer head), time and peak GPU memory of the new run. Exit code 1 if the new run has any failure,
output issue or network attempt.
"""
import argparse, json, statistics as st, sys
from pathlib import Path


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('base', type=Path); ap.add_argument('new', type=Path); ap.add_argument('--labels', nargs='*', default=[])
    a = ap.parse_args()
    labels = {}
    for p in a.labels:
        for c in read(p)['cases']:
            labels[c['name']] = c.get('reference_trl', c.get('expected_trl'))
    names = sorted({f.stem for f in a.new.glob('*.json')} & {f.stem for f in a.base.glob('*.json')})
    bad = 0; changed = []; secs = []; peak = []; llm = {'probes': 0, 'layer': 0}
    for n in names:
        b, x = read(a.base / f'{n}.json'), read(a.new / f'{n}.json'); rb, rx = b['row'], x['row']
        bad += rx['status'] == 'failed' or bool(rx.get('issues')) or bool(rx.get('network_attempts'))
        secs.append(rx['seconds']); peak.append(rx.get('peak_reserved_gib') or 0)
        head = (x.get('diag') or {}).get('readiness_head') or {}
        llm['probes'] += head.get('answers') is not None; llm['layer'] += head.get('layer') == 'used'
        if (rb['status'], rb['predicted_trl']) != (rx['status'], rx['predicted_trl']):
            key = n.split('-', 2)[-1] if n.startswith(('orig-', 'duplicate-', 'split3-')) else n
            changed.append(f"{n}: {rb['predicted_trl'] or rb['status']} -> {rx['predicted_trl'] or rx['status']} (label {labels.get(n, labels.get(key, '?'))})")
    print(f'cases compared {len(names)} | new run: failed {sum(read(a.new / f"{n}.json")["row"]["status"] == "failed" for n in names)}, '
          f'cases with issues/network/failure {bad} | probes answered {llm["probes"]}, layer head used {llm["layer"]} | '
          f'seconds median {st.median(secs):.1f} max {max(secs):.1f} | peak reserved max {max(peak):.2f} GiB')
    print(f'status/TRL changed: {len(changed)}'); [print('  ' + c) for c in changed]
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
