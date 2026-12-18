"""Phase 23: fit a new TRL head on TechPort TRAIN + the USGS report pool; choose it by grouped CV on TRAIN only.

Data (all labels from protocols, never edited):
  TechPort TRAIN  receipts/phase23/tp_train_protocol.json, engine run receipts/phase23/base_train, hidden states feat_train.npz
  USGS pool       receipts/phase20/harness_s21.json kind 'orig', engine run build/phase21/full/base_run_s21_v054up,
                  hidden states feat_usgs.npz
Features: H = mean-pooled Qwen3-1.7B state of one layer (z-scored), D = nine stage-digit log-probs, E = the engine's own 43
  stage-head inputs (32 profile values, 7 probe answers, 4 stage log-probs; zeros + a missing flag when the engine took the short
  route). The old layer-head probabilities are NOT used (that head was fitted on the USGS pool, which would leak labels).
Model: multinomial logistic regression; decision = argmax of expected Component A (exact 1, off by one 0.5).
Selection: GroupKFold(5) on TRAIN (TechPort groups, USGS report names), score = mean of per-level A over levels 1-9 (each level
  weighs the same, so rare TRL 1/8/9 count fully). The TEST set and batches E/F are not read here.
Run (pinned base): python tp_fit.py FEAT_DIR OUT.json
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

KIT = Path(__file__).resolve().parents[2]
A_SCORE = np.array([[1.0 if i == j else 0.5 if abs(i - j) == 1 else 0.0 for j in range(9)] for i in range(9)])
PROBES = ('operational_delivery', 'field_validated', 'limited_validation', 'field_system', 'software_release', 'example_only',
          'actual_event_operation')


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def engine_vec(run_dir, name):
    f = Path(run_dir) / f'{name}.json'
    if not f.exists():
        return None
    d = read(f)
    ft = d.get('features') or {}
    if not ft.get('profile_x') or not ft.get('probes7') or not ft.get('mc4'):
        return [0.0] * 43 + [1.0]
    return (list(ft['profile_x']) + [float(ft['probes7'][q]) for q in PROBES]
            + [float(ft['mc4'][k]) for k in 'ABCD'] + [0.0])


def load_set(npz, proto_cases, run_dir, group_of):
    z = np.load(npz)
    idx = {n: i for i, n in enumerate(z['names'])}
    rows = []
    for c in proto_cases:
        n = c['name']
        y = c.get('reference_trl', c.get('expected_trl'))
        if n not in idx or y is None:
            continue
        e = engine_vec(run_dir, n)
        if e is None:
            continue
        rows.append((n, int(y), group_of(c), idx[n], e))
    names = [r[0] for r in rows]
    y = np.array([r[1] for r in rows])
    groups = [r[2] for r in rows]
    take = [r[3] for r in rows]
    return dict(names=names, y=y, groups=groups, mean=z['mean'][take].astype(np.float32), mc9=z['mc9'][take],
                eng=np.array([r[4] for r in rows], dtype=float))


def design(s, layer, use):
    parts = []
    if 'H' in use:
        parts.append(s['mean'][:, layer, :])
    if 'D' in use:
        parts.append(s['mc9'])
    if 'E' in use:
        parts.append(s['eng'])
    return np.hstack(parts)


def decide(p):
    return (p @ A_SCORE).argmax(1) + 1


def a_score(pred, y):
    d = np.abs(pred - y)
    return np.where(d == 0, 1.0, np.where(d == 1, 0.5, 0.0))


def level_balanced(pred, y):
    per = {lvl: float(a_score(pred[y == lvl], y[y == lvl]).mean()) for lvl in range(1, 10) if (y == lvl).any()}
    return float(np.mean(list(per.values()))), per


N_PCA = 256       # hidden states are reduced to this many components, fitted on the training fold only


class Reducer:
    """z-score everything; when the design starts with a hidden state, replace it by its top N_PCA principal components."""
    def __init__(self, n_h):
        self.n_h = n_h  # width of the hidden-state block at the start of the design matrix (0 = none)
        self.has_h = n_h > 0

    def fit(self, X):
        from sklearn.decomposition import PCA
        if self.has_h:
            self.sh = StandardScaler().fit(X[:, :self.n_h])
            self.pca = PCA(N_PCA, random_state=0).fit(self.sh.transform(X[:, :self.n_h]))
        self.sc = StandardScaler().fit(self._raw(X))
        return self

    def _raw(self, X):
        if not self.has_h:
            return X
        return np.hstack([self.pca.transform(self.sh.transform(X[:, :self.n_h])), X[:, self.n_h:]])

    def transform(self, X):
        return self.sc.transform(self._raw(X))


def width(s, use):
    return int(s['mean'].shape[2]) if 'H' in use else 0


def fit(X, y, C, balanced, n_h=0):
    sc = Reducer(n_h).fit(X)
    m = LogisticRegression(C=C, max_iter=3000, class_weight='balanced' if balanced else None)
    m.fit(sc.transform(X), y)
    return sc, m


def proba(sc, m, X):
    p = np.zeros((len(X), 9))
    p[:, np.array(m.classes_) - 1] = m.predict_proba(sc.transform(X))
    return p


def main():
    feat, out = Path(sys.argv[1]), Path(sys.argv[2])
    tp = read(KIT / 'receipts/phase23/tp_train_protocol.json')['cases']
    us = [c for c in read(KIT / 'receipts/phase20/harness_s21.json')['cases'] if c['kind'] == 'orig']
    A = load_set(feat / 'feat_train.npz', tp, KIT / 'receipts/phase23/base_train', lambda c: 'tp:' + c['group'])
    B = load_set(feat / 'feat_usgs.npz', us, KIT / 'build/phase21/full/base_run_s21_v054up', lambda c: 'us:' + c['source'])
    S = {k: np.concatenate([A[k], B[k]]) if isinstance(A[k], np.ndarray) else A[k] + B[k] for k in A}
    dom = np.array(['tp'] * len(A['y']) + ['us'] * len(B['y']))
    print('train rows: techport', len(A['y']), 'usgs', len(B['y']), 'levels', dict(sorted(defaultdict(int, {int(k): int(v) for k, v in zip(*np.unique(S['y'], return_counts=True))}).items())), flush=True)
    gkf = GroupKFold(5)
    gid = {g: i for i, g in enumerate(sorted(set(S['groups'])))}
    groups = np.array([gid[g] for g in S['groups']])
    grid = []
    for use in ('E', 'D', 'DE', 'H', 'HD', 'HDE'):
        top = int(S['mean'].shape[1]) - 1
        for layer in ((round(top * 0.57), round(top * 0.79), top) if 'H' in use else (0,)):
            for C in ((0.01, 0.1) if 'H' in use else (0.05, 0.3)):
                for bal in (False, True):
                    grid.append((use, layer, C, bal))
    results = []
    for use, layer, C, bal in grid:
        X = design(S, layer, use)
        pred = np.zeros(len(S['y']), dtype=int)
        for tr, te in gkf.split(X, S['y'], groups):
            sc, m = fit(X[tr], S['y'][tr], C, bal, width(S, use))
            pred[te] = decide(proba(sc, m, X[te]))
        lb, per = level_balanced(pred, S['y'])
        r = dict(features=use, layer=layer, C=C, balanced=bal, level_balanced_A=round(lb, 4),
                 mean_A=round(float(a_score(pred, S['y']).mean()), 4),
                 tp_level_balanced_A=round(level_balanced(pred[dom == 'tp'], S['y'][dom == 'tp'])[0], 4),
                 us_mean_A=round(float(a_score(pred[dom == 'us'], S['y'][dom == 'us']).mean()), 4),
                 per_level={k: round(v, 3) for k, v in per.items()})
        results.append(r)
        print(json.dumps(r), flush=True)
    best = max(results, key=lambda r: r['level_balanced_A'])
    try:
        out.write_text(json.dumps(dict(rule='GroupKFold(5) on TRAIN only; pick max level-balanced A', best=best,
                                       grid=results), indent=1), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {out}: {e}')
    print('BEST', json.dumps(best))


if __name__ == '__main__':
    main()
