"""Phase 23: the single TEST evaluation of the chosen head (SELECTION.md): T+D+E, D from Qwen3-4B, C=4, balanced.

Fitted on all TRAIN rows (TechPort TRAIN + USGS pool). Scored on TechPort TEST (NASA trlCurrent; also trlBegin), USGS batch E
and batch F, against the shipped 0.5.7 engine's run files. Same tables and scope variants as tp_eval.py.
Run (pinned base): python tp_eval_text.py FEAT_DIR_4B TEXT_DIR OUT.json
"""
import json, sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_fit as F  # noqa: E402
import tp_fit_text as FT  # noqa: E402
from tp_eval import SCOPE_MIN_COVERAGE, table  # noqa: E402

CHOSEN = dict(features='TDE', C=4.0, balanced=True)


def main():
    feat, text_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    S, _ = FT.train_sets(feat, text_dir)
    model = FT.TextModel(CHOSEN['features'], CHOSEN['C'], CHOSEN['balanced']).fit(S['text'], np.hstack([S['mc9'], S['eng']]), S['y'])
    sets = {
        'techport_test': (F.KIT / 'receipts/phase23/tp_test_protocol.json', 'feat_test.npz', F.KIT / 'receipts/phase23/base_test', 'text_test.json'),
        'usgs_batch_e': (F.KIT / 'receipts/phase20/batch_e_protocol.json', 'feat_e.npz', F.KIT / 'receipts/phase22/v057_runs/e', 'text_e.json'),
        'usgs_batch_f': (F.KIT / 'receipts/phase20/batch_f_protocol.json', 'feat_f.npz', F.KIT / 'receipts/phase22/v057_runs/f', 'text_f.json'),
    }
    report = dict(head=CHOSEN, train_rows=len(S['y']), scope_min_coverage=SCOPE_MIN_COVERAGE, sets={}, cases={})
    for name, (proto, npz, run, tfile) in sets.items():
        cases = F.read(proto)['cases']
        T = F.load_set(feat / npz, cases, run, lambda c: c['name'])
        texts = FT.texts_for(T['names'], text_dir / tfile)
        newp = F.decide(model.proba(texts, np.hstack([T['mc9'], T['eng']])))
        base, new, new_scope, routes = [], [], [], Counter()
        byname = {c['name']: c for c in cases}
        for i, n in enumerate(T['names']):
            row = F.read(Path(run) / f'{n}.json')
            r = row['row']
            routes[(row.get('diag') or {}).get('route')] += 1
            base.append(r['predicted_trl'])
            oos = r['status'] == 'abstained' and (r.get('reason') or '') == 'out of scope'
            cov = ((row.get('diag') or {}).get('scope') or {}).get('target_coverage')
            new.append(r['predicted_trl'] if oos else int(newp[i]))
            new_scope.append(r['predicted_trl'] if oos and (cov is None or cov < SCOPE_MIN_COVERAGE) else int(newp[i]))
            report['cases'][f'{name}/{n}'] = dict(label=int(T['y'][i]), baseline=r['predicted_trl'], new=new[-1], new_scope=new_scope[-1])
        res = dict(n_scored=len(T['names']), not_scored=sorted(set(byname) - set(T['names'])), routes=dict(routes),
                   baseline=table(base, list(T['y'])), new=table(new, list(T['y'])), new_with_scope_fix=table(new_scope, list(T['y'])))
        if name == 'techport_test':
            yb = [byname[n]['trl_begin'] for n in T['names']]
            res['vs_trl_begin'] = dict(baseline=table(base, yb), new=table(new, yb), new_with_scope_fix=table(new_scope, yb))
        report['sets'][name] = res
        print(name, 'baseline', res['baseline']['mean_A'], res['baseline']['level_balanced_A'], '| new', res['new']['mean_A'],
              res['new']['level_balanced_A'], '| new+scope', res['new_with_scope_fix']['mean_A'], res['new_with_scope_fix']['level_balanced_A'],
              flush=True)
    try:
        out.write_text(json.dumps(report, indent=1, default=int), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {out}: {e}')


if __name__ == '__main__':
    main()
