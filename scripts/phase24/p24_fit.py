"""Phase 24 step 2 (PLAN.md): grouped CV for a v5 TRL head on TRAINING data only.

Training rows: phase 23 TechPort TRAIN + USGS pool (exactly as phase 23) + phase 24 DTRAIN (NASA project descriptions).
Same model family, grid, GroupKFold(5) and criterion (maximum level-balanced Component A) as phase 23 tp_fit_text.py, so the
phase 23 choice (TDE, C 4, balanced) is one grid point and is compared on equal terms. DTEST is never read here.
Run (pinned base): python p24_fit.py FEAT23 TEXT23 FEAT24 TEXT24 OUT.json
"""
import json, sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase23'))
import tp_fit as F  # noqa: E402
import tp_fit_text as FT  # noqa: E402

KIT = F.KIT


def merge(*parts):
    keys = set.intersection(*(set(p) for p in parts))
    return {k: np.concatenate([p[k] for p in parts]) if isinstance(parts[0][k], np.ndarray) else sum((list(p[k]) for p in parts), [])
            for k in keys}


def load_features(npz, cases, run_dir, group_of):
    """tp_fit.load_set with a readable error when the feature file is missing or unreadable."""
    try:
        return F.load_set(npz, cases, run_dir, group_of)
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(f'cannot load features {npz}: {type(e).__name__}: {e}')


def training_rows(feat23, text23, feat24, text24):
    for npz in (feat23 / 'feat_train.npz', feat23 / 'feat_usgs.npz'):
        if not npz.is_file():
            raise SystemExit(f'missing feature file {npz}')
    S23, dom23 = FT.train_sets(feat23, text23)
    cases = F.read(KIT / 'receipts/phase24/desc_dtrain_protocol.json')['cases']
    D = load_features(feat24 / 'feat_dtrain.npz', cases, KIT / 'receipts/phase24/base_dtrain', lambda c: 'td:' + c['group'])
    D['text'] = FT.texts_for(D['names'], text24 / 'text_dtrain.json')
    missing_text = sum(1 for t in D['text'] if not t)
    if missing_text:
        raise SystemExit(f'{missing_text} DTRAIN rows have no summary text: feature extraction is incomplete')
    S = merge(S23, D)
    dom = np.concatenate([dom23, np.array(['td'] * len(D['y']))])
    return S, dom


def main():
    if len(sys.argv) != 6:
        raise SystemExit('usage: p24_fit.py FEAT23 TEXT23 FEAT24 TEXT24 OUT.json')
    feat23, text23, feat24, text24, out = (Path(a) for a in sys.argv[1:])
    S, dom = training_rows(feat23, text23, feat24, text24)
    print('train rows', {d: int((dom == d).sum()) for d in ('tp', 'us', 'td')},
          'levels', {int(k): int(v) for k, v in zip(*np.unique(S['y'], return_counts=True))}, flush=True)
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
                    m = FT.TextModel(use, C, bal).fit(list(texts[tr]), dense[tr], S['y'][tr])
                    pred[te] = F.decide(m.proba(list(texts[te]), dense[te]))
                lb, per = F.level_balanced(pred, S['y'])
                r = dict(features=use, C=C, balanced=bal, level_balanced_A=round(lb, 4),
                         mean_A=round(float(F.a_score(pred, S['y']).mean()), 4),
                         per_level={k: round(v, 3) for k, v in per.items()})
                for d in ('tp', 'us', 'td'):
                    k = dom == d
                    r[f'{d}_mean_A'] = round(float(F.a_score(pred[k], S['y'][k]).mean()), 4)
                    r[f'{d}_level_balanced_A'] = round(F.level_balanced(pred[k], S['y'][k])[0], 4)
                results.append(r)
                print(json.dumps(r), flush=True)
    best = max(results, key=lambda r: r['level_balanced_A'])
    try:
        out.write_text(json.dumps(dict(rule='GroupKFold(5) on TRAIN only (phase 23 TRAIN + USGS pool + DTRAIN); max level-balanced A',
                                       rows={d: int((dom == d).sum()) for d in ('tp', 'us', 'td')}, best=best, grid=results),
                                  indent=1), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {out}: {e}')
    print('BEST', json.dumps(best))


if __name__ == '__main__':
    main()
