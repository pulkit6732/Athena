"""Phase 23: one evaluation of the CV-chosen head (fitted on all TRAIN) against the shipped engine on unseen sets.

Unseen sets: TechPort TEST (labels: NASA trlCurrent, also scored against trlBegin), USGS batch E and batch F (team labels).
Baseline = the shipped 0.5.7 engine's TRL from its run files (abstention scores 0.25, as in the kit).
New = the shipped engine's TRL unless it abstained 'out of scope' (kept: the new head does not judge relevance); otherwise
the new head's expected-A TRL.
Run (pinned base): python tp_eval.py FEAT_DIR FIT.json OUT.json
"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_fit as F  # noqa: E402

KIT = F.KIT
SCOPE_MIN_COVERAGE = 0.8  # chosen on TechPort TRAIN (64/80 false out-of-scope rescued) and USGS wrong targets (far 40/40, near 31/40 kept)


def table(pred, y):
    """pred: list of int or None (abstain); y: labels."""
    rows, tot = {}, []
    for lvl in range(1, 10):
        idx = [i for i, v in enumerate(y) if v == lvl]
        if not idx:
            continue
        a = [0.25 if pred[i] is None else float(F.a_score(np.array([pred[i]]), np.array([lvl]))[0]) for i in idx]
        rows[lvl] = dict(n=len(idx), exact=sum(pred[i] == lvl for i in idx),
                         within1=sum(pred[i] is not None and abs(pred[i] - lvl) <= 1 for i in idx),
                         A=round(float(np.mean(a)), 3), predicted=dict(Counter('abst' if pred[i] is None else pred[i] for i in idx)))
        tot += a
    return dict(per_level=rows, n=len(tot), mean_A=round(float(np.mean(tot)), 4) if tot else None,
                level_balanced_A=round(float(np.mean([r['A'] for r in rows.values()])), 4) if rows else None,
                exact=sum(r['exact'] for r in rows.values()), within1=sum(r['within1'] for r in rows.values()))


def main():
    feat, fitp, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    best = F.read(fitp)['best']
    use, layer, C, bal = best['features'], best['layer'], best['C'], best['balanced']
    tp = F.read(KIT / 'receipts/phase23/tp_train_protocol.json')['cases']
    us = [c for c in F.read(KIT / 'receipts/phase20/harness_s21.json')['cases'] if c['kind'] == 'orig']
    A = F.load_set(feat / 'feat_train.npz', tp, KIT / 'receipts/phase23/base_train', lambda c: c['group'])
    B = F.load_set(feat / 'feat_usgs.npz', us, KIT / 'build/phase21/full/base_run_s21_v054up', lambda c: c['source'])
    S = {k: np.concatenate([A[k], B[k]]) if isinstance(A[k], np.ndarray) else A[k] + B[k] for k in A}
    sc, m = F.fit(F.design(S, layer, use), S['y'], C, bal, F.width(S, use))
    sets = {
        'techport_test': (KIT / 'receipts/phase23/tp_test_protocol.json', 'feat_test.npz', KIT / 'receipts/phase23/base_test'),
        'usgs_batch_e': (KIT / 'receipts/phase20/batch_e_protocol.json', 'feat_e.npz', KIT / 'receipts/phase22/v057_runs/e'),
        'usgs_batch_f': (KIT / 'receipts/phase20/batch_f_protocol.json', 'feat_f.npz', KIT / 'receipts/phase22/v057_runs/f'),
    }
    report = dict(head=best, train_rows=len(S['y']), sets={})
    for name, (proto, npz, run) in sets.items():
        cases = F.read(proto)['cases']
        T = F.load_set(feat / npz, cases, run, lambda c: c['name'])
        newp = F.decide(F.proba(sc, m, F.design(T, layer, use)))
        base, new, new_scope, routes = [], [], [], Counter()
        byname = {c['name']: c for c in cases}
        for i, n in enumerate(T['names']):
            row = F.read(Path(run) / f'{n}.json')
            r = row['row']
            routes[(row.get('diag') or {}).get('route')] += 1
            base.append(r['predicted_trl'])
            oos = r['status'] == 'abstained' and (r.get('reason') or '') == 'out of scope'
            new.append(r['predicted_trl'] if oos else int(newp[i]))
            # Scope rule chosen on TRAIN + USGS wrong-target cases (not on TEST): out of scope only if target coverage < 0.8 too.
            cov = ((row.get('diag') or {}).get('scope') or {}).get('target_coverage')
            new_scope.append(r['predicted_trl'] if oos and (cov is None or cov < SCOPE_MIN_COVERAGE) else int(newp[i]))
        missing = sorted(set(byname) - set(T['names']))
        res = dict(n_scored=len(T['names']), not_scored=missing, routes=dict(routes),
                   baseline=table(base, list(T['y'])), new=table(new, list(T['y'])),
                   new_with_scope_fix=table(new_scope, list(T['y'])))
        if name == 'techport_test':
            yb = [byname[n]['trl_begin'] for n in T['names']]
            res['vs_trl_begin'] = dict(baseline=table(base, yb), new=table(new, yb), new_with_scope_fix=table(new_scope, yb))
        report['sets'][name] = res
        print(name, 'baseline', res['baseline']['mean_A'], res['baseline']['level_balanced_A'], '| new', res['new']['mean_A'],
              res['new']['level_balanced_A'], '| new+scope fix', res['new_with_scope_fix']['mean_A'],
              res['new_with_scope_fix']['level_balanced_A'], flush=True)
    try:
        out.write_text(json.dumps(report, indent=1, default=int), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {out}: {e}')


if __name__ == '__main__':
    main()
