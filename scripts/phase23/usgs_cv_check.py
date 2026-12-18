"""Phase 23 code check: grouped CV of tp_fit's feature sets on the USGS pool alone (no TechPort data, no test data)."""
import json, sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_fit as F  # noqa: E402

feat = Path(sys.argv[1])
us = [c for c in F.read(F.KIT / 'receipts/phase20/harness_s21.json')['cases'] if c['kind'] == 'orig']
S = F.load_set(feat / 'feat_usgs.npz', us, F.KIT / 'build/phase21/full/base_run_s21_v054up', lambda c: c['source'] + ':' + c['name'].split('-')[-1])
print('rows', len(S['y']), 'levels', dict(zip(*[x.tolist() for x in np.unique(S['y'], return_counts=True)])))
gid = {g: i for i, g in enumerate(sorted(set(S['groups'])))}
groups = np.array([gid[g] for g in S['groups']])
for use, layer, C in (('E', 0, 0.3), ('D', 0, 0.3), ('H', 28, 0.01), ('H', 20, 0.01), ('HDE', 20, 0.01)):
    X = F.design(S, layer, use)
    pred = np.zeros(len(S['y']), dtype=int)
    for tr, te in GroupKFold(5).split(X, S['y'], groups):
        sc, m = F.fit(X[tr], S['y'][tr], C, False, F.width(S, use))
        pred[te] = F.decide(F.proba(sc, m, X[te]))
    lb, per = F.level_balanced(pred, S['y'])
    print(use, layer, C, 'mean A', round(float(F.a_score(pred, S['y']).mean()), 3), 'level-balanced', round(lb, 3),
          {k: round(v, 2) for k, v in per.items()}, flush=True)
