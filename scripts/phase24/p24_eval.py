"""Phase 24 step 3 (PLAN.md): the single evaluation of the v5 head chosen by p24_fit.py.

v5 = the 'best' grid point of receipts/phase24/fit_v5.json, refitted on all training rows (phase 23 TRAIN + USGS pool + DTRAIN).
Scored once on DTEST (NASA project descriptions) and on the phase 23 replication set (fresh for v5). Compared with the real
engine runs of shipped 0.5.7 and candidate 0.6.0-tp on the same cases. Scope rule as phase 23 (SCOPE_MIN_COVERAGE).
Run (pinned base): python p24_eval.py FEAT23 TEXT23 FEAT24 TEXT24 OUT.json
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase23'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_fit as F  # noqa: E402
import tp_fit_text as FT  # noqa: E402
from tp_eval import SCOPE_MIN_COVERAGE, table  # noqa: E402
from p24_fit import load_features, training_rows  # noqa: E402

KIT = F.KIT


def engine_pred(run_dir, name):
    row = F.read(Path(run_dir) / f'{name}.json')
    return row['row']['predicted_trl'], row


def main():
    if len(sys.argv) != 6:
        raise SystemExit('usage: p24_eval.py FEAT23 TEXT23 FEAT24 TEXT24 OUT.json')
    feat23, text23, feat24, text24, out = (Path(a) for a in sys.argv[1:])
    chosen = F.read(KIT / 'receipts/phase24/fit_v5.json')['best']
    S, _ = training_rows(feat23, text23, feat24, text24)
    model = FT.TextModel(chosen['features'], chosen['C'], chosen['balanced']).fit(S['text'], np.hstack([S['mc9'], S['eng']]), S['y'])
    sets = {
        'dtest': (KIT / 'receipts/phase24/desc_dtest_protocol.json', feat24 / 'feat_dtest.npz', text24 / 'text_dtest.json',
                  KIT / 'receipts/phase24/base_dtest', KIT / 'receipts/phase24/v060_dtest'),
        'replication': (KIT / 'receipts/phase23/tp_rep_protocol.json', feat24 / 'feat_rep.npz', text24 / 'text_rep.json',
                        KIT / 'receipts/phase23/rep/base', KIT / 'receipts/phase23/rep/v060'),
    }
    report = dict(v5=chosen, train_rows=len(S['y']), scope_min_coverage=SCOPE_MIN_COVERAGE, sets={}, cases={})
    for name, (proto, npz, tfile, base_dir, v060_dir) in sets.items():
        cases = F.read(proto)['cases']
        T = load_features(npz, cases, base_dir, lambda c: c['name'])
        texts = FT.texts_for(T['names'], tfile)
        if any(not t for t in texts):
            raise SystemExit(f'{name}: {sum(not t for t in texts)} cases have no summary text')
        p5 = F.decide(model.proba(texts, np.hstack([T['mc9'], T['eng']])))
        byname = {c['name']: c for c in cases}
        preds = {'base': [], 'v060': [], 'v5': []}
        for i, n in enumerate(T['names']):
            b, row = engine_pred(base_dir, n)
            v, _ = engine_pred(v060_dir, n)
            r = row['row']
            oos = r['status'] == 'abstained' and (r.get('reason') or '') == 'out of scope'
            cov = ((row.get('diag') or {}).get('scope') or {}).get('target_coverage')
            v5 = b if oos and (cov is None or cov < SCOPE_MIN_COVERAGE) else int(p5[i])
            preds['base'].append(b); preds['v060'].append(v); preds['v5'].append(v5)
            report['cases'][f'{name}/{n}'] = dict(label=int(T['y'][i]), base=b, v060=v, v5=v5,
                                                  states_trl=byname[n].get('states_trl'))
        y = list(T['y'])
        yb = [byname[n]['trl_begin'] for n in T['names']]
        clean = [i for i, n in enumerate(T['names']) if not byname[n].get('states_trl')]
        res = dict(n_scored=len(y), not_scored=sorted(set(byname) - set(T['names'])))
        for eng, p in preds.items():
            res[eng] = dict(vs_trl_current=table(p, y), vs_trl_begin=table(p, yb),
                            no_trl_in_text=table([p[i] for i in clean], [y[i] for i in clean]))
        report['sets'][name] = res
        print(name, 'n', len(y), {e: (res[e]['vs_trl_current']['mean_A'], res[e]['vs_trl_current']['level_balanced_A']) for e in preds},
              flush=True)
    try:
        out.write_text(json.dumps(report, indent=1, default=int), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {out}: {e}')


if __name__ == '__main__':
    main()
