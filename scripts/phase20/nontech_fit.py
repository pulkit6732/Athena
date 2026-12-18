"""E3 (phase 21): can document structure separate non-technical documents from real technical reports with ZERO false refusals?

Leave-one-out logistic regression (standardized, fitted inside each fold) on nontech_features.py rows. The acceptance rule was fixed
before looking: the threshold must sit above EVERY real report's out-of-fold probability (0 false refusals); report how many
non-technical documents it still catches. Also prints the feature means per class.
Run (pinned base): python nontech_fit.py FEATURES.json
"""
import json, sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NAMES = ['pages', 'chars_per_page', 'headings', 'quant_per_kw', 'captions_per_page', 'plan_per_kw', 'pages_with_quant']


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: nontech_fit.py FEATURES.json')
    try:
        rows = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {sys.argv[1]}: {e}')
    def doc_id(k):  # same report under different case names, e.g. R:orig-c-cir1383B and X:nontech-cir1383B
        return k.split(':', 1)[1].split('-')[-1].lower()
    by_doc = {}
    for k, r in rows.items():
        by_doc.setdefault(doc_id(k), set()).add(r['label'])
    conflict = sorted(d for d, labs in by_doc.items() if len(labs) > 1)
    print('reports labelled both real and non-technical (excluded as label conflicts):', conflict)
    keys = sorted(k for k in rows if doc_id(k) not in conflict); y = np.array([rows[k]['label'] for k in keys])
    X = np.array([[np.log1p(rows[k][n]) if n in ('pages', 'chars_per_page') else rows[k][n] for n in NAMES] for k in keys])
    for lab, name in ((1, 'non-technical'), (0, 'real reports')):
        print(f'{name:14s}', {n: round(float(X[y == lab, i].mean()), 3) for i, n in enumerate(NAMES)})
    oof = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=.5, class_weight='balanced', max_iter=2000)).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    neg_max = float(oof[y == 0].max()); worst = keys[int(np.argmax(np.where(y == 0, oof, -1)))]
    caught = [k for k, p, t in zip(keys, oof, y) if t == 1 and p > neg_max]
    print(f'highest real-report probability {neg_max:.3f} ({worst})')
    print(f'zero-false-refusal threshold catches {len(caught)} of {int(y.sum())} non-technical: {caught}')
    for thr in (.5, .7, .9):
        print(f'  threshold {thr}: non-technical caught {int(((oof > thr) & (y == 1)).sum())}/{int(y.sum())}, real reports refused {int(((oof > thr) & (y == 0)).sum())}/{int((y == 0).sum())}')
    print('non-technical probabilities:', {k: round(float(p), 3) for k, p, t in zip(keys, oof, y) if t == 1})


if __name__ == '__main__':
    main()
