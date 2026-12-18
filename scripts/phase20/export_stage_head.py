"""Export a phase-20 stage head (L6) from a harness run: the engine's own inputs, every labelled real report, chosen variant.

Inputs per report are exactly what the runtime passes to StageHead.probabilities: the 32 readiness-profile values (captured from
the engine), the 7 Qwen3-1.7B probe answers in QUESTION_NAMES order and the 4 stage log-probs in STAGE_LETTERS order.
Run (pinned base): python export_stage_head.py PKG_DIR PROTOCOL.json RUN_DIR OUT_ASSET.json --mass M --cap K [--C 0.1] [--selection TEXT]
The numpy arithmetic shipped in the asset must reproduce scikit-learn (max abs diff <= 1e-9) or nothing is written.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LAYER_EPS = 1e-4  # same as fit_layers.py: log(p + 1e-4) of the layer head's nine probabilities


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pkg', type=Path); ap.add_argument('protocol'); ap.add_argument('run', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--mass', type=float, required=True); ap.add_argument('--cap', type=int, required=True)
    ap.add_argument('--C', type=float, default=.1); ap.add_argument('--selection', default='')
    ap.add_argument('--layer-oof', type=Path, help='out-of-fold layer-head probabilities (export_layer_head.py): adds 9 inputs, format v2')
    ap.add_argument('--extra', nargs=2, metavar=('PROTOCOL', 'RUN_DIR'), help='more labelled reports (e.g. batch D) with runtime layer probs')
    ap.add_argument('--up-mass', type=float, help='P(TRL >= 8) above which the head may move the TRL up (absent: never up)')
    a = ap.parse_args()
    layer = read(a.layer_oof) if a.layer_oof else None
    sys.path.insert(0, str(a.pkg.resolve()))
    from participant_module.readiness_profile import FEATURE_NAMES
    from participant_module.llm_probe import QUESTION_NAMES
    from participant_module.evidence_judge import STAGE_QUESTION, STAGE_LETTERS
    X, y, src = [], [], {}
    for c in read(a.protocol)['cases']:
        f = a.run / f"{c['name']}.json"
        if c['kind'] != 'orig' or c['expected_trl'] is None or not f.exists():
            continue
        feat = read(f).get('features') or {}
        if not (feat.get('profile_x') and feat.get('probes7') and feat.get('mc4')):
            continue
        x = feat['profile_x'] + [feat['probes7'][q] for q in QUESTION_NAMES] + [feat['mc4'][k] for k in STAGE_LETTERS]
        if layer is not None:
            if c['name'] not in layer:
                raise SystemExit(f"no out-of-fold layer probabilities for {c['name']}")
            x += [float(np.log(v + LAYER_EPS)) for v in layer[c['name']]]
        X.append(x)
        y.append(c['expected_trl']); s = c['source'].split(':')[0]; src[s] = src.get(s, 0) + 1
    if a.extra:
        if layer is None:
            raise SystemExit('--extra needs --layer-oof (the extra rows use the stage head v2 inputs)')
        for c in read(a.extra[0])['cases']:
            f = Path(a.extra[1]) / f"{c['name']}.json"
            feat = (read(f).get('features') or {}) if f.exists() else {}
            if not (feat.get('profile_x') and feat.get('probes7') and feat.get('mc4') and feat.get('layer_probs')) or c['reference_trl'] is None:
                continue
            X.append(feat['profile_x'] + [feat['probes7'][q] for q in QUESTION_NAMES] + [feat['mc4'][k] for k in STAGE_LETTERS]
                     + [float(np.log(v + LAYER_EPS)) for v in feat['layer_probs']])
            y.append(c['reference_trl']); src['extra'] = src.get('extra', 0) + 1
    X, y = np.array(X, dtype=float), np.array(y)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=a.C, max_iter=5000).fit(sc.transform(X), y)
    z = (X - sc.mean_) / sc.scale_; lg = z @ lr.coef_.T + lr.intercept_
    p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    diff = float(np.abs(p - lr.predict_proba(sc.transform(X))).max())
    if diff > 1e-9:
        raise SystemExit(f'export arithmetic differs from scikit-learn by {diff}')
    asset = dict(format='athena-stagehead-v2' if layer is not None else 'athena-stagehead-v1',
                 feature_names=list(FEATURE_NAMES) + list(QUESTION_NAMES) + [f'stage_{x}' for x in STAGE_LETTERS]
                 + ([f'layer_p{t}' for t in range(1, 10)] if layer is not None else []),
                 stage_question=STAGE_QUESTION, stage_letters=list(STAGE_LETTERS), llm_catalog_id='qwen3-4b-instruct-2507-nf4', probe_catalog_id='qwen3-1.7b',
                 mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_.tolist(), intercept=lr.intercept_.tolist(),
                 classes=[int(c) for c in lr.classes_], override_mass=a.mass, max_override_trl=a.cap, up_mass=a.up_mass,
                 provenance=dict(trainer='scikit-learn LogisticRegression (multinomial, L2), StandardScaler', C=a.C, n_reports=len(y), sources=src,
                                 labels='organizer TRL estimates for the 99 public reports; team labels written from abstracts for the others (not expert labels)',
                                 features='captured from the engine itself on harness s20 (scripts/phase20/harness_run.py)', selection=a.selection,
                                 export_check_max_abs_diff=diff))
    try:
        a.out.write_text(json.dumps(asset, indent=1), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {a.out}: {e}')
    print('wrote', a.out, 'classes', asset['classes'], 'reports', len(y), src, 'export diff', diff)


if __name__ == '__main__':
    main()
