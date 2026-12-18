"""Export the L4a layer head (phase 20) and the out-of-fold layer probabilities the stage head v2 is trained on.

Layer head: Qwen3-1.7B, mean over prompt tokens of the chosen hidden layer (fit_layers_s20: best = mean_28, the last block), on the
engine's summary region with the nine-option stage question; StandardScaler -> PCA(32) -> multinomial LR (C=0.05), fitted on every
labelled real report. The stage head must never see in-sample layer probabilities, so the same pipeline is also run GroupKFold(5)
out-of-fold (same folds as fit_layers.py) and those probabilities are written for export_stage_head.py --layer-oof.
The numpy arithmetic in the asset must reproduce scikit-learn (max abs diff <= 1e-9) or nothing is written.
Run (pinned base): python export_layer_head.py LAYERS.npz OUT_ASSET.json OUT_OOF.json [--layer 28] [--pool mean]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layer_features import STAGE9_QUESTION  # noqa: E402

PCA_DIM, C = 32, .05


def fit(X, y):
    sc = StandardScaler().fit(X); pca = PCA(PCA_DIM, random_state=0).fit(sc.transform(X))
    lr = LogisticRegression(C=C, max_iter=4000).fit(pca.transform(sc.transform(X)), y)
    return sc, pca, lr


def numpy_probs(X, sc, pca, lr):
    z = ((X - sc.mean_) / sc.scale_ - pca.mean_) @ pca.components_.T
    lg = z @ lr.coef_.T + lr.intercept_
    p = np.exp(lg - lg.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('layers'); ap.add_argument('out_asset', type=Path); ap.add_argument('out_oof', type=Path)
    ap.add_argument('--layer', type=int, default=28); ap.add_argument('--pool', default='mean', choices=('mean', 'last'))
    a = ap.parse_args()
    try:
        L = np.load(a.layers)
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {a.layers}: {e}')
    keep = L['labels'] > 0
    X = L[a.pool][keep, a.layer].astype(np.float64); y = L['labels'][keep]; names = L['names'][keep]
    oof = np.zeros((len(y), 9))
    for tr, te in GroupKFold(5).split(X, y, names):
        sc, pca, lr = fit(X[tr], y[tr])
        oof[np.ix_(te, lr.classes_ - 1)] = numpy_probs(X[te], sc, pca, lr)
    sc, pca, lr = fit(X, y)
    diff = float(np.abs(numpy_probs(X, sc, pca, lr) - lr.predict_proba(pca.transform(sc.transform(X)))).max())
    if diff > 1e-9:
        raise SystemExit(f'export arithmetic differs from scikit-learn by {diff}')
    asset = dict(format='athena-layerhead-v1', catalog_id='qwen3-1.7b', layer=a.layer, pool=a.pool, question=STAGE9_QUESTION,
                 mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), pca_mean=pca.mean_.tolist(), pca_components=pca.components_.tolist(),
                 coef=lr.coef_.tolist(), intercept=lr.intercept_.tolist(), classes=[int(c) for c in lr.classes_],
                 provenance=dict(trainer=f'StandardScaler -> PCA({PCA_DIM}) -> LogisticRegression(C={C}) (scikit-learn)', n_reports=int(len(y)),
                                 labels='organizer TRL estimates (99 public) + team labels from abstracts (not expert labels)',
                                 selection='receipts/phase20/fit_layers_s20.json: best of 58 layer/pool options by grouped-CV band-balanced A',
                                 export_check_max_abs_diff=diff))
    try:
        a.out_asset.write_text(json.dumps(asset), encoding='utf-8')
        a.out_oof.write_text(json.dumps({str(n): [round(float(v), 6) for v in p] for n, p in zip(names, oof)}), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write outputs: {e}')
    print('wrote', a.out_asset, f'{a.out_asset.stat().st_size / 1e6:.2f} MB', 'classes', asset['classes'], 'reports', len(y), 'export diff', diff)


if __name__ == '__main__':
    main()
