"""Phase 23: export the chosen head (SELECTION.md) as candidates/stage1_v060_tp/assets/athena_trlhead_v4.json.

Fits exactly the model tp_eval_text.py scored (same rows, same settings), writes numpy weights as JSON, then checks that the
shipped numpy code (participant_module/trl_head_v4.py) reproduces scikit-learn's probabilities on every TEST, E and F case
(max abs difference <= 1e-9) and gives the same TRLs; nothing is written if it does not.
Run (pinned base): python tp_export.py FEAT_DIR_4B TEXT_DIR
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_fit as F  # noqa: E402
import tp_fit_text as FT  # noqa: E402
from tp_eval_text import CHOSEN  # noqa: E402

PKG = F.KIT / 'candidates/stage1_v060_tp'
sys.path.insert(0, str(PKG))
from participant_module.trl_head_v4 import STAGE9_QUESTION, TrlHeadV4  # noqa: E402

sys.path.insert(0, str(F.KIT / 'scripts/phase20'))
from layer_features import STAGE9_QUESTION as TRAIN_QUESTION  # noqa: E402

JUDGE = 'qwen3-4b-instruct-2507-nf4'


def main():
    feat, text_dir = Path(sys.argv[1]), Path(sys.argv[2])
    if STAGE9_QUESTION != TRAIN_QUESTION:
        raise SystemExit('runtime stage question differs from the one the features were extracted with')
    S, _ = FT.train_sets(feat, text_dir)
    dense = np.hstack([S['mc9'], S['eng']])
    m = FT.TextModel(CHOSEN['features'], CHOSEN['C'], CHOSEN['balanced']).fit(S['text'], dense, S['y'])
    vocab = {t: int(i) for t, i in m.vec.vocabulary_.items()}
    asset = dict(format='athena-trlhead-v4', judge_catalog_id=JUDGE, stage9_question=STAGE9_QUESTION,
                 vocabulary=vocab, idf=m.vec.idf_.tolist(), coef=m.m.coef_.tolist(), intercept=m.m.intercept_.tolist(),
                 classes=[int(c) for c in m.m.classes_], dense_mean=m.sc.mean_.tolist(), dense_scale=m.sc.scale_.tolist(),
                 dense_weight=0.1, scope_min_coverage=0.8, train_rows=int(len(S['y'])),
                 provenance=('Phase 23. Logistic regression (C=4, balanced) over TF-IDF of the summary region + Qwen3-4B nine-digit '
                             'stage log-probs + the 43 readiness-route inputs. Trained on 670 NASA TechPort documents (TRL fields '
                             'set by NASA, trlCurrent) and 247 USGS reports (organizer estimates and team abstract labels, not expert). '
                             'Chosen by GroupKFold(5) on training data only (receipts/phase23/SELECTION.md).'))
    out = PKG / 'assets/athena_trlhead_v4.json'
    tmp = out.with_suffix('.tmp')
    try:
        tmp.write_text(json.dumps(asset), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {tmp}: {e}')
    head = TrlHeadV4(tmp, JUDGE)
    worst, mismatched, n = 0.0, [], 0
    for npz, proto, run, tfile in (('feat_test.npz', 'receipts/phase23/tp_test_protocol.json', 'receipts/phase23/base_test', 'text_test.json'),
                                   ('feat_e.npz', 'receipts/phase20/batch_e_protocol.json', 'receipts/phase22/v057_runs/e', 'text_e.json'),
                                   ('feat_f.npz', 'receipts/phase20/batch_f_protocol.json', 'receipts/phase22/v057_runs/f', 'text_f.json')):
        T = F.load_set(feat / npz, F.read(F.KIT / proto)['cases'], F.KIT / run, lambda c: c['name'])
        texts = FT.texts_for(T['names'], text_dir / tfile)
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
    tmp.replace(out)
    print('wrote', out, round(out.stat().st_size / 1e6, 1), 'MB')


if __name__ == '__main__':
    main()
