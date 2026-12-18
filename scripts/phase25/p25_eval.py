"""Phase 25 step 3 (PLAN.md): the single evaluation on H25 (fresh TechPort PDFs, NASA labels) and PEER (another team's labels).

Engines compared on the same cases:
- base: shipped 0.5.7, real engine run (receipts/phase25/base_<set>);
- v5:   candidate 0.7.0-desc head, refitted exactly as in p24_eval (phase 24 rows, fit_v5.json choice); the 0.7.0 engine matched
        this offline head on 438/438 cases (receipts/phase24/V070_PARITY.json);
- v6:   the fit_v6.json choice refitted on all phase 25 training rows.
Scope rule as phases 23-24. Paired bootstrap (10,000, seed 25) of v6 - v5 and v6 - base on Component A.
Run (pinned base): python p25_eval.py FEAT23 TEXT23 FEAT24 TEXT24 FEAT25 TEXT25 OUT.json
"""
import json, random, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase23'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase24'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_fit as F  # noqa: E402
import tp_fit_text as FT  # noqa: E402
from tp_eval import SCOPE_MIN_COVERAGE, table  # noqa: E402
from p24_fit import load_features, training_rows as rows24  # noqa: E402
from p25_fit import training_rows as rows25  # noqa: E402

KIT = F.KIT


def a_one(p, y):
    return 0.25 if p is None else float(F.a_score(np.array([p]), np.array([y]))[0])


def bootstrap(diffs, seed=25, n=10000):
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return dict(mean=round(sum(diffs) / len(diffs), 4), lo95=round(means[int(0.025 * n)], 4), hi95=round(means[int(0.975 * n) - 1], 4))


def fit(choice, S):
    return FT.TextModel(choice['features'], choice['C'], choice['balanced']).fit(S['text'], np.hstack([S['mc9'], S['eng']]), S['y'])


def main():
    if len(sys.argv) != 8:
        raise SystemExit('usage: p25_eval.py FEAT23 TEXT23 FEAT24 TEXT24 FEAT25 TEXT25 OUT.json')
    feat23, text23, feat24, text24, feat25, text25, out = (Path(a) for a in sys.argv[1:])
    c5 = F.read(KIT / 'receipts/phase24/fit_v5.json')['best']
    c6 = F.read(KIT / 'receipts/phase25/fit_v6.json')['best']
    S24, _ = rows24(feat23, text23, feat24, text24)
    S25, _ = rows25(feat23, text23, feat24, text24, feat25, text25)
    models = {'v5': fit(c5, S24), 'v6': fit(c6, S25)}
    report = dict(v5=c5, v6=c6, train_rows=dict(v5=len(S24['y']), v6=len(S25['y'])), scope_min_coverage=SCOPE_MIN_COVERAGE,
                  sets={}, cases={})
    for name in ('h25', 'peer'):
        cases = F.read(KIT / f'receipts/phase25/{name}_protocol.json')['cases']
        base_dir = KIT / f'receipts/phase25/base_{name}'
        T = load_features(feat25 / f'feat_{name}.npz', cases, base_dir, lambda c: c['name'])
        texts = FT.texts_for(T['names'], text25 / f'text_{name}.json')
        if any(not t for t in texts):
            raise SystemExit(f'{name}: {sum(not t for t in texts)} cases have no summary text')
        X = np.hstack([T['mc9'], T['eng']])
        head = {k: F.decide(m.proba(texts, X)) for k, m in models.items()}
        byname = {c['name']: c for c in cases}
        preds = {'base': [], 'v5': [], 'v6': []}
        for i, n in enumerate(T['names']):
            row = F.read(base_dir / f'{n}.json')
            b, r = row['row']['predicted_trl'], row['row']
            oos = r['status'] == 'abstained' and (r.get('reason') or '') == 'out of scope'
            cov = ((row.get('diag') or {}).get('scope') or {}).get('target_coverage')
            keep_base = oos and (cov is None or cov < SCOPE_MIN_COVERAGE)
            preds['base'].append(b)
            for k in ('v5', 'v6'):
                preds[k].append(b if keep_base else int(head[k][i]))
            report['cases'][f'{name}/{n}'] = dict(label=int(T['y'][i]), base=b, v5=preds['v5'][-1], v6=preds['v6'][-1])
        y = [int(v) for v in T['y']]
        res = dict(n_scored=len(y), not_scored=sorted(set(byname) - set(T['names'])))
        for eng, p in preds.items():
            res[eng] = dict(vs_trl_current=table(p, y))
            yb = [byname[n].get('trl_begin') for n in T['names']]
            if all(v is not None for v in yb):
                res[eng]['vs_trl_begin'] = table(p, yb)
        a = {eng: [a_one(p, t) for p, t in zip(preds[eng], y)] for eng in preds}
        res['v6_minus_v5'] = bootstrap([x - z for x, z in zip(a['v6'], a['v5'])])
        res['v6_minus_base'] = bootstrap([x - z for x, z in zip(a['v6'], a['base'])])
        res['v5_minus_base'] = bootstrap([x - z for x, z in zip(a['v5'], a['base'])])
        report['sets'][name] = res
        print(name, 'n', len(y), {e: (res[e]['vs_trl_current']['mean_A'], res[e]['vs_trl_current']['exact']) for e in preds},
              'v6-v5', res['v6_minus_v5'], flush=True)
    try:
        out.write_text(json.dumps(report, indent=1, default=int), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {out}: {e}')


if __name__ == '__main__':
    main()
