"""TRL 8-9 (phase 20): can the stage head move a report UP to TRL 8-9 without moving TRL <= 7 reports up by mistake?

Data: 242 labelled pool reports (engine inputs from harness s20 + out-of-fold layer-head probabilities) and the 17 batch-D reports
(engine inputs and layer-head probabilities from the v054_L6 run; batch D was never seen by the layer head). Stage head v2 features.
GroupKFold(5) over reports. Decision per variant: down-override as v2 (P(TRL<=5) > 0.5 -> stage TRL), then up-override if
P(TRL>=8) > m_up -> stage TRL (expected-A best) when it is above the current TRL. Reports false ups (pred >= 8 with label <= 7).
Run (pinned base): python fit_up.py OUT.json
"""
import json, sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KIT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KIT / 'scripts/phase19'), str(KIT / 'candidates/stage1_v054_L6')]
import metric as M  # noqa: E402
from participant_module.llm_probe import QUESTION_NAMES  # noqa: E402
from participant_module.evidence_judge import STAGE_LETTERS  # noqa: E402

A_TABLE = np.array([[1. if i == j else .5 if abs(i - j) == 1 else 0. for j in range(9)] for i in range(9)])
EPS, DOWN_MASS, DOWN_CAP = 1e-4, .5, 5


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def row(feat, layer_probs):
    return feat['profile_x'] + [feat['probes7'][q] for q in QUESTION_NAMES] + [feat['mc4'][k] for k in STAGE_LETTERS] + [float(np.log(v + EPS)) for v in layer_probs]


def load_rows():
    X, y, prof, names, src = [], [], [], [], []
    oof = read(KIT / 'receipts/phase20/layer_oof_s20.json')
    for c in read(KIT / 'receipts/phase20/harness_s20.json')['cases']:
        f = KIT / 'build/phase20/run_s20_v054' / f"{c['name']}.json"
        if c['kind'] != 'orig' or c['expected_trl'] is None or not f.exists() or c['name'] not in oof:
            continue
        o = read(f); feat = o.get('features') or {}
        if not (feat.get('profile_x') and feat.get('probes7') and feat.get('mc4')):
            continue
        X.append(row(feat, oof[c['name']])); y.append(c['expected_trl']); names.append(c['name']); src.append('pool')
        prof.append((o['diag'].get('low_gate') or {}).get('profile_trl') or int(np.argmax(o['diag']['expected_component_a'])) + 1)
    for c in read(KIT / 'receipts/phase20/batch_d_protocol.json')['cases']:
        o = read(KIT / 'build/phase20/d_stage1_v054_L6' / f"{c['name']}.json"); feat = o.get('features') or {}
        if not (feat.get('profile_x') and feat.get('probes7') and feat.get('mc4') and feat.get('layer_probs')):
            continue
        X.append(row(feat, feat['layer_probs'])); y.append(c['reference_trl']); names.append('D:' + c['name']); src.append('D')
        prof.append((o['diag'].get('low_gate') or {}).get('profile_trl') or int(np.argmax(o['diag']['expected_component_a'])) + 1)
    return np.array(X, dtype=float), np.array(y), np.array(prof), np.array(names), np.array(src)


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: fit_up.py OUT.json')
    X, y, prof, names, src = load_rows()
    P = np.zeros((len(y), 9))
    for tr, te in GroupKFold(5).split(X, y, names):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=5000)).fit(X[tr], y[tr])
        P[np.ix_(te, m.classes_ - 1)] = m.predict_proba(X[te])
    stage = (P @ A_TABLE).argmax(1) + 1
    down = np.where((P[:, :DOWN_CAP].sum(1) > DOWN_MASS) & (stage < prof), stage, prof)
    report = dict(n=len(y), from_D=int((src == 'D').sum()), labels={int(k): int((y == k).sum()) for k in sorted(set(y))}, variants={})
    for m_up in (None, .2, .3, .4, .5, .6, .7, .8):
        final = down.copy()
        if m_up is not None:
            up = (P[:, 7:].sum(1) > m_up) & (stage > final)
            final = np.where(up, stage, final)
        recs = [dict(pred=int(p), label=int(t), group=n) for p, t, n in zip(final, y, names)]
        r = M.evaluate(recs, draws=300)
        hi = y >= 8
        report['variants'][str(m_up)] = dict(a_band_balanced=r['a_band_balanced'], a_public_mix=r['a_public_mix'], per_band=r['per_band'],
                                             trl89_exact=int(((final == y) & hi).sum()), trl89_within1=int(((abs(final - y) <= 1) & hi).sum()), trl89_n=int(hi.sum()),
                                             false_up_to_8_9=int(((final >= 8) & (y <= 7)).sum()), moved_up=int((final > down).sum()))
        v = report['variants'][str(m_up)]
        print(f"m_up {m_up}: band-bal {v['a_band_balanced']:.4f} pub-mix {v['a_public_mix']:.4f} TRL8-9 exact {v['trl89_exact']}/{v['trl89_n']} "
              f"within1 {v['trl89_within1']} | false ups {v['false_up_to_8_9']} | moved up {v['moved_up']} | bands {v['per_band']}")
    try:
        Path(sys.argv[1]).write_text(json.dumps(report, indent=1), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {sys.argv[1]}: {e}')


if __name__ == '__main__':
    main()
