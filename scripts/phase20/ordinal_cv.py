"""P3 (phase 21): does an ordinal model beat the current multinomial stage head, especially on TRL 1-3? CPU only, saved features.

Same 259 rows and features as fit_up.py (pool engine inputs + out-of-fold layer probs, batch D runtime layer probs). GroupKFold(5) by
report. Models: (a) multinomial LR (the current stage-head family, C=0.1); (b) Frank & Hall ordinal: one LR per threshold
P(TRL > k), combined into P(TRL = k). Decision for both: argmax of expected kit A. Reports exact, within one, mean absolute error,
per-band A (band-balanced) and per-level recall. No decision rule (down/up override) is applied here: this compares the heads only.
Run (pinned base): python ordinal_cv.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_up import load_rows, A_TABLE, M  # noqa: E402  (same data, A table and metric as the up-rule study)


def frank_hall(Xtr, ytr, Xte):
    P_gt = []
    for k in range(1, 9):  # P(TRL > k)
        t = (ytr > k).astype(int)
        if t.min() == t.max():
            P_gt.append(np.full(len(Xte), float(t[0]))); continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=5000)).fit(Xtr, t)
        P_gt.append(m.predict_proba(Xte)[:, 1])
    G = np.column_stack([np.ones(len(Xte))] + P_gt + [np.zeros(len(Xte))])  # P(TRL > 0) = 1, P(TRL > 9) = 0
    G = np.minimum.accumulate(G, axis=1)  # enforce monotone thresholds
    return np.clip(G[:, :-1] - G[:, 1:], 0, None)  # P(TRL = k), k = 1..9


def multinomial(Xtr, ytr, Xte):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=5000)).fit(Xtr, ytr)
    P = np.zeros((len(Xte), 9)); P[:, m.classes_ - 1] = m.predict_proba(Xte); return P


def report(name, pred, y, names):
    r = M.evaluate([dict(pred=int(p), label=int(t), group=g) for p, t, g in zip(pred, y, names)], draws=300)
    rec = {k: f'{int(((pred == k) & (y == k)).sum())}/{int((y == k).sum())}' for k in sorted(set(y))}
    print(f'{name:12s} exact {np.mean(pred == y):.3f} within1 {np.mean(abs(pred - y) <= 1):.3f} MAE {np.mean(abs(pred - y)):.3f} '
          f'band-bal {r["a_band_balanced"]:.3f} | bands {r["per_band"]} | recall {rec}')


def main():
    X, y, prof, names, src = load_rows()
    out = {k: np.zeros((len(y), 9)) for k in ('multinomial', 'ordinal')}
    for tr, te in GroupKFold(5).split(X, y, names):
        out['multinomial'][te] = multinomial(X[tr], y[tr], X[te]); out['ordinal'][te] = frank_hall(X[tr], y[tr], X[te])
    print(f'{len(y)} reports, labels', {int(k): int((y == k).sum()) for k in sorted(set(y))})
    report('profile only', prof, y, names)
    for k, P in out.items():
        report(k, (P @ A_TABLE).argmax(1) + 1, y, names)
    # End to end: the shipped decision rule (down if P(<=5) > 0.5 and below the profile TRL; up if P(>=8) > 0.7 and above it)
    a_case = lambda pred: np.array([1. if p == t else .5 if abs(p - t) == 1 else 0. for p, t in zip(pred, y)])
    final = {}
    for k, P in out.items():
        stage = (P @ A_TABLE).argmax(1) + 1
        f = np.where((P[:, :5].sum(1) > .5) & (stage < prof), stage, prof)
        final[k] = np.where((P[:, 7:].sum(1) > .7) & (stage > f), stage, f)
        report(k + '+rules', final[k], y, names)
        print(f'   false ups to 8-9: {int(((final[k] >= 8) & (y <= 7)).sum())}')
    d = a_case(final['ordinal']) - a_case(final['multinomial'])
    rng = np.random.default_rng(0); boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    print(f'paired A difference ordinal - multinomial (with rules): mean {d.mean():+.4f}, 95% CI [{np.percentile(boots, 2.5):+.4f}, '
          f'{np.percentile(boots, 97.5):+.4f}], cases better {int((d > 0).sum())} worse {int((d < 0).sum())}')


if __name__ == '__main__':
    main()
