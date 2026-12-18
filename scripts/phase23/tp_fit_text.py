"""Phase 23: CV of text models (TF-IDF of the engine's summary region), alone and joined with the DE features. TRAIN only.

Same rows, groups, folds (GroupKFold(5) over the same group ids) and score (level-balanced A) as tp_fit.py, so results compare
directly. The TF-IDF vocabulary and weights are fitted inside each training fold only.
Run (pinned base): python tp_fit_text.py FEAT_DIR TEXT_DIR OUT.json
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_fit as F  # noqa: E402


class TextModel:
    def __init__(self, use, C, balanced, min_df=3):
        self.use, self.C, self.balanced, self.min_df = use, C, balanced, min_df

    def _X(self, texts, dense, fit):
        if fit:
            self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=self.min_df, max_features=40000, sublinear_tf=True,
                                       token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]{2,}\b')
            T = self.vec.fit_transform(texts)
        else:
            T = self.vec.transform(texts)
        if 'D' not in self.use and 'E' not in self.use:
            return T
        if fit:
            self.sc = StandardScaler().fit(dense)
        return hstack([T, csr_matrix(self.sc.transform(dense) * 0.1)]).tocsr()

    def fit(self, texts, dense, y):
        self.m = LogisticRegression(C=self.C, max_iter=4000, class_weight='balanced' if self.balanced else None)
        self.m.fit(self._X(texts, dense, True), y)
        return self

    def proba(self, texts, dense):
        p = np.zeros((len(texts), 9))
        p[:, np.array(self.m.classes_) - 1] = self.m.predict_proba(self._X(texts, dense, False))
        return p


def texts_for(names, *paths):
    d = {}
    for p in paths:
        d.update(F.read(p))
    return [d.get(n, '') for n in names]


def train_sets(feat, text_dir):
    tp = F.read(F.KIT / 'receipts/phase23/tp_train_protocol.json')['cases']
    us = [c for c in F.read(F.KIT / 'receipts/phase20/harness_s21.json')['cases'] if c['kind'] == 'orig']
    A = F.load_set(feat / 'feat_train.npz', tp, F.KIT / 'receipts/phase23/base_train', lambda c: 'tp:' + c['group'])
    B = F.load_set(feat / 'feat_usgs.npz', us, F.KIT / 'build/phase21/full/base_run_s21_v054up', lambda c: 'us:' + c['source'])
    S = {k: np.concatenate([A[k], B[k]]) if isinstance(A[k], np.ndarray) else A[k] + B[k] for k in A}
    S['text'] = texts_for(S['names'], text_dir / 'text_train.json', text_dir / 'text_usgs.json')
    dom = np.array(['tp'] * len(A['y']) + ['us'] * len(B['y']))
    return S, dom


def main():
    feat, text_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    S, dom = train_sets(feat, text_dir)
    gid = {g: i for i, g in enumerate(sorted(set(S['groups'])))}
    groups = np.array([gid[g] for g in S['groups']])
    dense = np.hstack([S['mc9'], S['eng']])
    texts = np.array(S['text'], dtype=object)
    results = []
    for use in ('T', 'TDE'):
        for C in (1.0, 4.0, 16.0):
            for bal in (False, True):
                pred = np.zeros(len(S['y']), dtype=int)
                for tr, te in GroupKFold(5).split(dense, S['y'], groups):
                    m = TextModel(use, C, bal).fit(list(texts[tr]), dense[tr], S['y'][tr])
                    pred[te] = F.decide(m.proba(list(texts[te]), dense[te]))
                lb, per = F.level_balanced(pred, S['y'])
                r = dict(features=use, layer=0, C=C, balanced=bal, level_balanced_A=round(lb, 4),
                         mean_A=round(float(F.a_score(pred, S['y']).mean()), 4),
                         tp_level_balanced_A=round(F.level_balanced(pred[dom == 'tp'], S['y'][dom == 'tp'])[0], 4),
                         us_mean_A=round(float(F.a_score(pred[dom == 'us'], S['y'][dom == 'us']).mean()), 4),
                         per_level={k: round(v, 3) for k, v in per.items()})
                results.append(r)
                print(json.dumps(r), flush=True)
    best = max(results, key=lambda r: r['level_balanced_A'])
    try:
        out.write_text(json.dumps(dict(rule='GroupKFold(5) on TRAIN only; pick max level-balanced A', best=best, grid=results),
                                  indent=1), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {out}: {e}')
    print('BEST', json.dumps(best))


if __name__ == '__main__':
    main()
