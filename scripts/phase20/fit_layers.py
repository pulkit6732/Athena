"""Phase-20 layer fits from one harness run (CPU). Every number is out-of-fold; nothing here touches a package.

  L4a  per Qwen3-1.7B layer (last-token / mean state): standardized PCA(32) + multinomial LR -> TRL, expected-A decode
  L6   stage-head variants on the engine's own inputs (32 profile + 7 probes + 4 stage log-probs) [+ the best L4a layer's OOF
       probabilities], with the production override rule at several thresholds, and as a full replacement of the profile TRL
  L7   scope signals (domain_relevance, domain_top5, target_coverage) on real reports vs wrong targets: the strictest rule with
       zero abstentions on real labelled reports, and how many wrong targets it catches
Folds: GroupKFold(5) over reports, and leave-one-source-out (public, hard, low, holdout, lowb, c) as the harder check.
Run (pinned base): python fit_layers.py PROTOCOL.json RUN_DIR LAYERS.npz OUT.json
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase19'))
import metric as M  # noqa: E402

A_TABLE = np.array([[1. if i == j else .5 if abs(i - j) == 1 else 0. for j in range(9)] for i in range(9)])


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def decode(P, classes):
    full = np.zeros((len(P), 9))
    full[:, np.array(classes) - 1] = P
    return (full @ A_TABLE).argmax(1) + 1, full


def summary(pred, y, groups):
    r = M.evaluate([dict(pred=int(p) if p > 0 else None, label=int(t), group=g) for p, t, g in zip(pred, y, groups)], draws=500)  # <=0 = abstained
    return {k: r[k] for k in ('n', 'a_mean', 'a_band_balanced', 'a_public_mix', 'per_band')}


def oof(X, y, groups, folds, C=.1, pca=None):
    P = np.zeros((len(y), 9)); classes_all = sorted(set(y))
    for tr, te in folds.split(X, y, groups):
        steps = [StandardScaler()] + ([PCA(min(pca, len(tr) - 1), random_state=0)] if pca else []) + [LogisticRegression(C=C, max_iter=4000)]
        m = make_pipeline(*steps).fit(X[tr], y[tr])
        P[np.ix_(te, np.array(m.classes_) - 1)] = m.predict_proba(X[te])
    return P, classes_all


def main():
    if len(sys.argv) != 5:
        raise SystemExit('usage: fit_layers.py PROTOCOL.json RUN_DIR LAYERS.npz OUT.json')
    try:
        lay = np.load(sys.argv[3])
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {sys.argv[3]}: {e}')
    proto, run, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[4])
    cases = {c['name']: c for c in read(proto)['cases']}
    rep = {}
    # ---------- engine inputs from the harness run ----------
    rows = []
    for name, c in cases.items():
        f = run / f'{name}.json'
        if c['kind'] != 'orig' or c['expected_trl'] is None or not f.exists():
            continue
        o = read(f); feat = o.get('features') or {}; diag = o.get('diag') or {}
        if not (feat.get('profile_x') and feat.get('probes7') and feat.get('mc4')) or o['row']['status'] == 'failed':
            continue
        lg = diag.get('low_gate') or {}
        prof_trl = lg.get('profile_trl') or (int(np.argmax(diag['expected_component_a'])) + 1 if diag.get('expected_component_a') else o['row']['predicted_trl'])
        rows.append(dict(name=name, source=c['source'].split(':')[0], y=c['expected_trl'], prod=o['row']['predicted_trl'] if o['row']['status'] == 'completed' else None,
                         prof=prof_trl, x=feat['profile_x'] + [feat['probes7'][k] for k in sorted(feat['probes7'])] + [feat['mc4'][k] for k in 'ABCD']))
    y = np.array([r['y'] for r in rows]); X = np.array([r['x'] for r in rows], dtype=float); src = np.array([r['source'] for r in rows])
    names = [r['name'] for r in rows]
    rep['n_reports'] = len(rows); rep['labels'] = {int(k): int((y == k).sum()) for k in sorted(set(y))}
    prod = np.array([r['prod'] if r['prod'] is not None else -1 for r in rows]); prof = np.array([r['prof'] for r in rows])
    rep['production_v053'] = summary(np.where(prod > 0, prod, 0), y, names)
    rep['profile_only'] = summary(prof, y, names)
    splits = dict(groupkfold=GroupKFold(5), leave_source_out=LeaveOneGroupOut())
    gsplit = dict(groupkfold=np.array(names), leave_source_out=src)
    # ---------- L4a: layer by layer ----------
    idx = {n: i for i, n in enumerate(lay['names'])}
    keep = [i for i, n in enumerate(names) if n in idx]
    L = {}
    for kind in ('last', 'mean'):
        H = lay[kind][[idx[names[i]] for i in keep]].astype(np.float32)
        for layer in range(H.shape[1]):
            P, cl = oof(H[:, layer], y[keep], np.array(names)[keep], GroupKFold(5), C=.05, pca=32)
            pred, _ = decode(P[:, np.array(cl) - 1], cl)
            L[f'{kind}_{layer}'] = summary(pred, y[keep], np.array(names)[keep])
    best = max(L, key=lambda k: L[k]['a_band_balanced'])
    rep['L4a'] = dict(best=best, best_result=L[best], per_layer={k: (v['a_mean'], v['a_band_balanced']) for k, v in L.items()})
    # ---------- L6: stage-head variants ----------
    kind, layer = best.split('_'); Hb = np.zeros((len(rows), 9))
    if len(keep) == len(rows):
        Pb, cl = oof(lay[kind][[idx[n] for n in names], int(layer)].astype(np.float32), y, np.array(names), GroupKFold(5), C=.05, pca=32)
        Hb = Pb
    variants = {}
    for split, folds in splits.items():
        for feats in ('engine', 'engine+layer'):
            Xf = X if feats == 'engine' else np.hstack([X, np.log(Hb + 1e-4)])
            P, cl = oof(Xf, y, gsplit[split], folds, C=.1)
            full = P
            stage_trl = (full @ A_TABLE).argmax(1) + 1
            variants[f'{split}/{feats}/replace'] = summary(stage_trl, y, names)
            for mass in (.5, .6, .7, .8, .9):
                for cap in (3, 4, 5):
                    low = full[:, :cap].sum(1) > mass
                    final = np.where(low & (stage_trl < prof), stage_trl, prof)
                    variants[f'{split}/{feats}/override>{mass}/max{cap}'] = summary(final, y, names)
    rep['L6'] = variants
    # ---------- L7: scope ----------
    sc = defaultdict(list)
    for name, c in cases.items():
        f = run / f'{name}.json'
        if not f.exists():
            continue
        s = ((read(f).get('diag') or {}).get('scope')) or {}
        if s.get('domain_top5') is None:
            continue
        grp = 'real' if c['kind'] in ('orig', 'distractor') and c['expected_trl'] is not None else c['kind'] if c['kind'].startswith('wrong') else None
        if grp:
            sc[grp].append((s['domain_top5'], s['target_coverage'], s['domain_relevance']))
    real = np.array(sc['real']); rules = {}
    for wk in ('wrong_far', 'wrong_near'):
        W = np.array(sc[wk]) if sc[wk] else np.zeros((0, 3))
        for j, nm in enumerate(('domain_top5', 'target_coverage', 'domain_relevance')):
            thr = float(real[:, j].min()) if len(real) else None  # strictest cut with zero abstentions on real reports
            rules[f'{wk}/{nm}<{thr:.3f}' if thr is not None else f'{wk}/{nm}'] = dict(caught=int((W[:, j] < thr).sum()) if thr is not None else 0, of=len(W))
        if len(real) and len(W):
            t5, tc = np.quantile(real[:, 0], .0), np.quantile(real[:, 1], .0)
            rules[f'{wk}/top5<{t5:.3f}&cover<{tc:.3f}'] = dict(caught=int(((W[:, 0] < t5) & (W[:, 1] < tc)).sum()), of=len(W))
    rep['L7'] = dict(real_n=len(real), real_min=real.min(0).tolist() if len(real) else None, real_q05=np.quantile(real, .05, 0).tolist() if len(real) else None,
                     wrong={k: np.array(v).mean(0).tolist() for k, v in sc.items() if k != 'real'}, rules=rules)
    try:
        out.write_text(json.dumps(rep, indent=1, default=float), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {out}: {e}')
    print(json.dumps({k: rep[k] for k in ('n_reports', 'labels', 'production_v053', 'profile_only')}, default=float))
    print('L4a best', best, rep['L4a']['best_result'])
    top = sorted(variants.items(), key=lambda kv: -kv[1]['a_band_balanced'])[:8]
    for k, v in top:
        print('L6', k, v['a_mean'], v['a_band_balanced'], v['a_public_mix'])
    print('L7', json.dumps(rep['L7'], default=float)[:1500])


if __name__ == '__main__':
    main()
