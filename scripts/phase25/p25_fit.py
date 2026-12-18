"""Phase 25 step 2 (PLAN.md): grouped CV for a v6 TRL head on TRAINING rows only.

Training rows = phase 24 training rows (phase 23 TRAIN + USGS pool + DTRAIN) + T25 (fresh TechPort PDFs) + NTRS (TRL 8-9 reports
matched to TechPort projects). Same model family, grid, GroupKFold(5) and criterion (max level-balanced A) as phase 24, so the
v5 choice is one grid point compared on equal terms. H25 and PEER are never read here.
TechPort groups share one namespace ('tp:<group>') so a technology seen in several sets stays in one fold.
Run (pinned base): python p25_fit.py FEAT23 TEXT23 FEAT24 TEXT24 FEAT25 TEXT25 OUT.json
"""
import json, sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase23'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase24'))
import tp_fit as F  # noqa: E402
import tp_fit_text as FT  # noqa: E402
from p24_fit import load_features, merge, training_rows as rows24  # noqa: E402

KIT = F.KIT
DOMAINS = ('tp', 'us', 'td', 't25', 'nt')


def extra_set(split, feat25, text25):
    proto = KIT / f'receipts/phase25/{split}_protocol.json'
    npz = feat25 / f'feat_{split}.npz'
    if not npz.is_file():
        raise SystemExit(f'missing feature file {npz}')
    cases = F.read(proto)['cases']
    D = load_features(npz, cases, KIT / f'receipts/phase25/base_{split}', lambda c: 'tp:' + c['group'])
    D['text'] = FT.texts_for(D['names'], text25 / f'text_{split}.json')
    missing = sum(1 for t in D['text'] if not t)
    if missing:
        raise SystemExit(f'{missing} {split} rows have no summary text: feature extraction is incomplete')
    return D


def training_rows(feat23, text23, feat24, text24, feat25, text25):
    S24, dom24 = rows24(feat23, text23, feat24, text24)
    T = extra_set('t25', feat25, text25)
    N = extra_set('ntrs', feat25, text25)
    S = merge(S24, T, N)
    dom = np.concatenate([dom24, np.array(['t25'] * len(T['y'])), np.array(['nt'] * len(N['y']))])
    return S, dom


def main():
    if len(sys.argv) != 8:
        raise SystemExit('usage: p25_fit.py FEAT23 TEXT23 FEAT24 TEXT24 FEAT25 TEXT25 OUT.json')
    *dirs, out = (Path(a) for a in sys.argv[1:])
    S, dom = training_rows(*dirs)
    print('train rows', {d: int((dom == d).sum()) for d in DOMAINS},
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
                for d in DOMAINS:
                    k = dom == d
                    if k.any():
                        r[f'{d}_mean_A'] = round(float(F.a_score(pred[k], S['y'][k]).mean()), 4)
                results.append(r)
                print(json.dumps(r), flush=True)
    best = max(results, key=lambda r: r['level_balanced_A'])
    try:
        out.write_text(json.dumps(dict(rule='GroupKFold(5) on training rows only (phase 24 rows + T25 + NTRS); max level-balanced A',
                                       rows={d: int((dom == d).sum()) for d in DOMAINS}, best=best, grid=results),
                                  indent=1), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {out}: {e}')
    print('BEST', json.dumps(best))


if __name__ == '__main__':
    main()
