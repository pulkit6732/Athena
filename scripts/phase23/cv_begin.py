"""Phase 23 secondary analysis (TRAIN only): same CV as tp_fit, but TechPort rows labelled with NASA trlBegin instead of trlCurrent.

Purpose: measure how much of the TechPort difficulty is label timing (proposal-time documents vs end-of-project TRL).
Not used to choose the head. Run (pinned base): python cv_begin.py FEAT_DIR
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_fit as F  # noqa: E402

feat = Path(sys.argv[1])
tp = F.read(F.KIT / 'receipts/phase23/tp_train_protocol.json')['cases']
begin = {c['name']: c['trl_begin'] for c in tp}
A = F.load_set(feat / 'feat_train.npz', tp, F.KIT / 'receipts/phase23/base_train', lambda c: c['group'])
gid = {g: i for i, g in enumerate(sorted(set(A['groups'])))}
groups = np.array([gid[g] for g in A['groups']])
for label in ('current', 'begin'):
    y = A['y'] if label == 'current' else np.array([begin[n] for n in A['names']])
    for use, layer, C in (('DE', 0, 0.05), ('HDE', 28, 0.01)):
        X = F.design(A, layer, use)
        pred = np.zeros(len(y), dtype=int)
        for tr, te in GroupKFold(5).split(X, y, groups):
            sc, m = F.fit(X[tr], y[tr], C, True, F.width(A, use))
            pred[te] = F.decide(F.proba(sc, m, X[te]))
        lb, per = F.level_balanced(pred, y)
        print('TechPort TRAIN only, label', label, use, 'mean A', round(float(F.a_score(pred, y).mean()), 3),
              'level-balanced', round(lb, 3), 'exact', int((pred == y).sum()), 'of', len(y), {k: round(v, 2) for k, v in per.items()}, flush=True)
