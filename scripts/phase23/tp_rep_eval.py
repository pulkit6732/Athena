"""Phase 23 replication scoring (pre-registered in SELECTION.md): shipped 0.5.7 vs 0.6.0-tp on the fresh TechPort set.

Reads receipts/phase23/tp_rep_protocol.json (NASA labels) and receipts/phase23/rep/{base,v060}/<case>.json (engine output).
Writes receipts/phase23/REPLICATION_RESULT.json. Exit 0 on success, 2 on unreadable protocol or unwritable output.
Nothing here changes any model, threshold or rule.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REC = ROOT / 'receipts' / 'phase23'


def a_score(pred, label):
    if pred is None:
        return 0.25
    return 1.0 if pred == label else 0.5 if abs(pred - label) == 1 else 0.0


def score(preds, cases, key):
    per = defaultdict(list)
    exact, near = defaultdict(int), defaultdict(int)
    for c in cases:
        lab, p = c[key], preds.get(c['name'])
        per[lab].append(a_score(p, lab))
        exact[lab] += p == lab
        near[lab] += p is not None and abs(p - lab) <= 1
    allv = [v for vs in per.values() for v in vs]
    return dict(mean_a=round(sum(allv) / len(allv), 4),
                level_balanced_a=round(sum(sum(v) / len(v) for v in per.values()) / len(per), 4),
                per_level={lvl: dict(n=len(per[lvl]), exact=exact[lvl], within_one=near[lvl], mean_a=round(sum(per[lvl]) / len(per[lvl]), 3))
                           for lvl in sorted(per)},
                exact=sum(exact.values()), within_one=sum(near.values()), n=len(allv))


def main():
    try:
        cases = json.loads((REC / 'tp_rep_protocol.json').read_text(encoding='utf-8'))['cases']
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps(dict(error=f'cannot read protocol: {exc}'))); return 2
    out = dict(n=len(cases), engines={}, missing={})
    for eng in ('base', 'v060'):
        preds, routes, missing = {}, defaultdict(int), []
        for c in cases:
            try:
                run = json.loads((REC / 'rep' / eng / f"{c['name']}.json").read_text(encoding='utf-8'))
            except (OSError, ValueError):
                missing.append(c['name']); preds[c['name']] = None; continue
            preds[c['name']] = run['row'].get('predicted_trl')
            routes[(run.get('diag') or {}).get('route')] += 1
        out['missing'][eng] = missing
        out['engines'][eng] = dict(trl_current=score(preds, cases, 'reference_trl'), trl_begin=score(preds, cases, 'trl_begin'),
                                   routes=dict(routes), predictions=preds)
    try:
        (REC / 'REPLICATION_RESULT.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    except OSError as exc:
        print(json.dumps(dict(error=f'cannot write result: {exc}'))); return 2
    for eng, r in out['engines'].items():
        cur, beg = r['trl_current'], r['trl_begin']
        print(eng, 'current: mean A', cur['mean_a'], 'lvl-bal', cur['level_balanced_a'], 'exact', cur['exact'], 'within1', cur['within_one'],
              '| begin: mean A', beg['mean_a'], '| routes', r['routes'], '| missing', len(out['missing'][eng]))
        print('   per level', {k: (v['exact'], v['within_one'], v['n']) for k, v in cur['per_level'].items()})
    return 0


if __name__ == '__main__':
    sys.exit(main())
