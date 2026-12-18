"""Phase 24 step 1 (PLAN.md): shipped 0.5.7 and candidate 0.6.0-tp, both unchanged, on DTEST (NASA project descriptions).

Reads receipts/phase24/desc_dtest_protocol.json and the engine runs receipts/phase24/{base_dtest,v060_dtest}/<case>.json.
Writes receipts/phase24/STEP1_RESULT.json. A missing run file counts as an abstention and is listed. Exit 2 on unreadable input.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase23'))
from tp_eval import table  # noqa: E402

REC = Path(__file__).resolve().parents[2] / 'receipts' / 'phase24'


def main():
    try:
        cases = json.loads((REC / 'desc_dtest_protocol.json').read_text(encoding='utf-8'))['cases']
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps(dict(error=f'cannot read protocol: {exc}'))); return 2
    out = dict(n=len(cases), engines={})
    y = [c['reference_trl'] for c in cases]
    yb = [c['trl_begin'] for c in cases]
    clean = [i for i, c in enumerate(cases) if not c['states_trl']]
    for eng in ('base', 'v060'):
        preds, missing, routes = [], [], {}
        for c in cases:
            try:
                run = json.loads((REC / f'{eng}_dtest' / f"{c['name']}.json").read_text(encoding='utf-8'))
            except (OSError, ValueError):
                missing.append(c['name']); preds.append(None); continue
            preds.append(run['row'].get('predicted_trl'))
            r = (run.get('diag') or {}).get('route')
            routes[r] = routes.get(r, 0) + 1
        out['engines'][eng] = dict(vs_trl_current=table(preds, y), vs_trl_begin=table(preds, yb),
                                   no_trl_in_text=table([preds[i] for i in clean], [y[i] for i in clean]),
                                   routes=routes, missing=missing)
        t = out['engines'][eng]['vs_trl_current']
        print(eng, 'mean A', t['mean_A'], 'lvl-bal', t['level_balanced_A'], 'exact', t['exact'], 'within1', t['within1'],
              '| no-TRL-in-text mean A', out['engines'][eng]['no_trl_in_text']['mean_A'],
              '| vs begin', out['engines'][eng]['vs_trl_begin']['mean_A'], '| missing', len(missing))
        print('   exact/n per level', {k: f"{v['exact']}/{v['n']}" for k, v in t['per_level'].items()})
        print('   routes', routes)
    try:
        (REC / 'STEP1_RESULT.json').write_text(json.dumps(out, indent=1, default=int), encoding='utf-8')
    except OSError as exc:
        print(json.dumps(dict(error=f'cannot write result: {exc}'))); return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
