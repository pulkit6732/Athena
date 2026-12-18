"""Score the phase-21 hard stress run against its frozen protocol and the unperturbed results of the same reports.

Run (pinned base): python stress_score.py PROTOCOL.json OUT_DIR BASE_RUN_DIR
OUT_DIR holds main/ (167 stress cases), budget30s/ and vram5/ (the base reports under 30 s budget and 5 GiB cap).
Pass rules: no failed case anywhere, no output issue, no network attempt; 'same_trl' kinds keep the unperturbed TRL;
time-pressure cases finish inside 30 s (+ adapter grace) and memory-pressure cases do not fail.
"""
import hashlib, json, sys
from collections import defaultdict
from pathlib import Path


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def row(folder, name):
    f = Path(folder) / f'{name}.json'
    return read(f)['row'] if f.exists() else None


def main():
    if len(sys.argv) != 4:
        raise SystemExit('usage: stress_score.py PROTOCOL.json OUT_DIR BASE_RUN_DIR')
    proto_path, out, base = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    try:
        text = proto_path.read_text(encoding='utf-8'); frozen = proto_path.with_suffix('.sha256').read_text(encoding='utf-8').strip()
    except OSError as e:
        raise SystemExit(f'cannot read the protocol: {e}')
    if hashlib.sha256(text.encode()).hexdigest() != frozen:
        raise SystemExit('stress protocol does not match its frozen hash')
    t = defaultdict(lambda: defaultdict(int)); changed = defaultdict(list); secs = defaultdict(list)
    for c in json.loads(text)['cases']:
        r = row(out / 'main', c['name']); k = c['kind']; t[k]['n'] += 1
        if r is None:
            t[k]['missing'] += 1; continue
        t[k][r['status']] += 1; t[k]['issues'] += r.get('issues') or 0; t[k]['network'] += r.get('network_attempts') or 0
        secs[k].append(r['seconds'])
        if c['expect'] == 'same_trl':
            b = row(base, c['base'])
            if b and (r['status'], r['predicted_trl']) != (b['status'], b['predicted_trl']):
                changed[k].append(f"{c['base'].split('-', 2)[-1]}: {b['predicted_trl']}->{r['predicted_trl'] if r['status'] == 'completed' else r.get('reason')}")
    print('kind            n  completed abstained failed missing issues network  max_s  TRL changed (same_trl kinds)')
    for k, v in t.items():
        print(f"{k:14s} {v['n']:3d} {v['completed']:9d} {v['abstained']:9d} {v['failed']:6d} {v['missing']:7d} {v['issues']:6d} {v['network']:7d} "
              f"{max(secs[k] or [0]):6.1f}  {len(changed[k])} {changed[k][:4] if changed[k] else ''}")
    for sub, limit in (('budget30s', 30.), ('vram5', 180.)):
        rows = [r for r in (row(out / sub, n) for n in (p.stem for p in (out / sub).glob('*.json'))) if r] if (out / sub).exists() else []
        if not rows:
            print(f'{sub}: no results'); continue
        st = defaultdict(int)
        for r in rows:
            st[r['status']] += 1
        print(f"{sub}: n {len(rows)} | {dict(st)} | issues {sum(r.get('issues') or 0 for r in rows)} | max {max(r['seconds'] for r in rows):.1f} s "
              f"(limit {limit:.0f} s: {'OK' if max(r['seconds'] for r in rows) <= limit + 5 else 'OVER'})")


if __name__ == '__main__':
    main()
