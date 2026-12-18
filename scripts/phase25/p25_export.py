"""Phase 25: export v6 (the CV choice in receipts/phase25/fit_v6.json, as scored by p25_eval.py) into candidate stage1_v080.

Same runtime and asset format as 0.7.0-desc (participant_module/trl_head_v4.py, 'athena-trlhead-v4'); only the weights change.
Nothing is written unless the shipped numpy code reproduces scikit-learn on every H25 and PEER case
(max abs probability difference <= 1e-9, identical TRLs).
Run (pinned base): python p25_export.py FEAT23 TEXT23 FEAT24 TEXT24 FEAT25 TEXT25
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase23'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase24'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_fit as F  # noqa: E402
import tp_fit_text as FT  # noqa: E402
from p24_fit import load_features  # noqa: E402
from p25_fit import DOMAINS, training_rows  # noqa: E402

PKG = F.KIT / 'candidates/stage1_v080'
sys.path.insert(0, str(PKG))
from participant_module.trl_head_v4 import STAGE9_QUESTION, TrlHeadV4  # noqa: E402

sys.path.insert(0, str(F.KIT / 'scripts/phase20'))
from layer_features import STAGE9_QUESTION as TRAIN_QUESTION  # noqa: E402

JUDGE = 'qwen3-4b-instruct-2507-nf4'


def main():
    if len(sys.argv) != 7:
        raise SystemExit('usage: p25_export.py FEAT23 TEXT23 FEAT24 TEXT24 FEAT25 TEXT25')
    dirs = [Path(a) for a in sys.argv[1:]]
    feat25, text25 = dirs[4], dirs[5]
    if STAGE9_QUESTION != TRAIN_QUESTION:
        raise SystemExit('runtime stage question differs from the one the features were extracted with')
    chosen = F.read(F.KIT / 'receipts/phase25/fit_v6.json')['best']
    S, dom = training_rows(*dirs)
    m = FT.TextModel(chosen['features'], chosen['C'], chosen['balanced']).fit(S['text'], np.hstack([S['mc9'], S['eng']]), S['y'])
    rows = {d: int((dom == d).sum()) for d in DOMAINS}
    asset = dict(format='athena-trlhead-v4', judge_catalog_id=JUDGE, stage9_question=STAGE9_QUESTION,
                 vocabulary={t: int(i) for t, i in m.vec.vocabulary_.items()}, idf=m.vec.idf_.tolist(), coef=m.m.coef_.tolist(),
                 intercept=m.m.intercept_.tolist(), classes=[int(c) for c in m.m.classes_], dense_mean=m.sc.mean_.tolist(),
                 dense_scale=m.sc.scale_.tolist(), dense_weight=0.1, scope_min_coverage=0.8, train_rows=int(len(S['y'])),
                 provenance=(f"Phase 25 v6. Logistic regression (C={chosen['C']}, balanced={chosen['balanced']}) over TF-IDF of the "
                             'summary region + Qwen3-4B nine-digit stage log-probs + the 43 readiness-route inputs. Trained on '
                             f"{rows['tp'] + rows['t25']} NASA TechPort documents, {rows['td']} NASA TechPort project descriptions and "
                             f"{rows['nt']} NASA NTRS reports matched by title to TRL 8-9 TechPort projects (TRL fields set by NASA, "
                             f"trlCurrent) and {rows['us']} USGS reports (organizer estimates and team abstract labels, not expert). "
                             'Chosen by GroupKFold(5) on training data only (receipts/phase25/PLAN.md, fit_v6.json).'))
    out = PKG / 'assets/athena_trlhead_v4.json'
    tmp = out.with_suffix('.tmp')
    try:
        tmp.write_text(json.dumps(asset), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {tmp}: {e}')
    head = TrlHeadV4(tmp, JUDGE)
    worst, mismatched, n = 0.0, [], 0
    for split in ('h25', 'peer'):
        T = load_features(feat25 / f'feat_{split}.npz', F.read(F.KIT / f'receipts/phase25/{split}_protocol.json')['cases'],
                          F.KIT / f'receipts/phase25/base_{split}', lambda c: c['name'])
        texts = FT.texts_for(T['names'], text25 / f'text_{split}.json')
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
