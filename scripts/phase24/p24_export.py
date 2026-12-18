"""Phase 24: export v5 (the CV choice in receipts/phase24/fit_v5.json, as scored by p24_eval.py) into candidate stage1_v070_desc.

Same runtime and asset format as phase 23 (participant_module/trl_head_v4.py, 'athena-trlhead-v4'); only the weights change.
Nothing is written unless the shipped numpy code reproduces scikit-learn on every DTEST and replication case
(max abs probability difference <= 1e-9, identical TRLs).
Run (pinned base): python p24_export.py FEAT23 TEXT23 FEAT24 TEXT24
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase23'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_fit as F  # noqa: E402
import tp_fit_text as FT  # noqa: E402
from p24_fit import load_features, training_rows  # noqa: E402

PKG = F.KIT / 'candidates/stage1_v070_desc'
sys.path.insert(0, str(PKG))
from participant_module.trl_head_v4 import STAGE9_QUESTION, TrlHeadV4  # noqa: E402

sys.path.insert(0, str(F.KIT / 'scripts/phase20'))
from layer_features import STAGE9_QUESTION as TRAIN_QUESTION  # noqa: E402

JUDGE = 'qwen3-4b-instruct-2507-nf4'


def main():
    if len(sys.argv) != 5:
        raise SystemExit('usage: p24_export.py FEAT23 TEXT23 FEAT24 TEXT24')
    feat23, text23, feat24, text24 = (Path(a) for a in sys.argv[1:])
    if STAGE9_QUESTION != TRAIN_QUESTION:
        raise SystemExit('runtime stage question differs from the one the features were extracted with')
    chosen = F.read(F.KIT / 'receipts/phase24/fit_v5.json')['best']
    S, dom = training_rows(feat23, text23, feat24, text24)
    m = FT.TextModel(chosen['features'], chosen['C'], chosen['balanced']).fit(S['text'], np.hstack([S['mc9'], S['eng']]), S['y'])
    rows = {d: int((dom == d).sum()) for d in ('tp', 'us', 'td')}
    asset = dict(format='athena-trlhead-v4', judge_catalog_id=JUDGE, stage9_question=STAGE9_QUESTION,
                 vocabulary={t: int(i) for t, i in m.vec.vocabulary_.items()}, idf=m.vec.idf_.tolist(), coef=m.m.coef_.tolist(),
                 intercept=m.m.intercept_.tolist(), classes=[int(c) for c in m.m.classes_], dense_mean=m.sc.mean_.tolist(),
                 dense_scale=m.sc.scale_.tolist(), dense_weight=0.1, scope_min_coverage=0.8, train_rows=int(len(S['y'])),
                 provenance=(f"Phase 24 v5. Logistic regression (C={chosen['C']}, balanced={chosen['balanced']}) over TF-IDF of the "
                             'summary region + Qwen3-4B nine-digit stage log-probs + the 43 readiness-route inputs. Trained on '
                             f"{rows['tp']} NASA TechPort documents and {rows['td']} NASA TechPort project descriptions (TRL fields set "
                             f"by NASA, trlCurrent) and {rows['us']} USGS reports (organizer estimates and team abstract labels, not "
                             'expert). Chosen by GroupKFold(5) on training data only (receipts/phase24/PLAN.md, fit_v5.json).'))
    out = PKG / 'assets/athena_trlhead_v4.json'
    tmp = out.with_suffix('.tmp')
    try:
        tmp.write_text(json.dumps(asset), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {tmp}: {e}')
    head = TrlHeadV4(tmp, JUDGE)
    worst, mismatched, n = 0.0, [], 0
    for npz, proto, run, tfile in ((feat24 / 'feat_dtest.npz', 'receipts/phase24/desc_dtest_protocol.json', 'receipts/phase24/base_dtest',
                                    text24 / 'text_dtest.json'),
                                   (feat24 / 'feat_rep.npz', 'receipts/phase23/tp_rep_protocol.json', 'receipts/phase23/rep/base',
                                    text24 / 'text_rep.json')):
        T = load_features(npz, F.read(F.KIT / proto)['cases'], F.KIT / run, lambda c: c['name'])
        texts = FT.texts_for(T['names'], tfile)
        ref = m.proba(texts, np.hstack([T['mc9'], T['eng']]))
        for i, name in enumerate(T['names']):
            p = head.probabilities(texts[i], T['mc9'][i], T['eng'][i])
            worst = max(worst, float(np.abs(p - ref[i]).max()))
            if TrlHeadV4.decide(p) != int(F.decide(ref[i:i + 1])[0]):
                mismatched.append(name)
            n += 1
    print('parity cases', n, 'max abs diff', worst, 'TRL mismatches', mismatched)
    if worst > 1e-9 or mismatched:
        tmp.unlink(missing_ok=True)
        raise SystemExit('numpy head does not reproduce scikit-learn: asset not written')
    try:
        tmp.replace(out)
    except OSError as e:
        raise SystemExit(f'cannot move {tmp} to {out}: {e}')
    print('wrote', out, round(out.stat().st_size / 1e6, 1), 'MB')


if __name__ == '__main__':
    main()
