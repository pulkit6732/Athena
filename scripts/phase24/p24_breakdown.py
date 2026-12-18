"""Phase 24: per-level breakdown of EVAL_V5.json and paired bootstrap of v5 against 0.6.0-tp and shipped 0.5.7.

Reads receipts/phase24/EVAL_V5.json; writes receipts/phase24/BREAKDOWN_V5.json. Nothing here changes any model.
"""
import json
import random
import sys
from pathlib import Path

REC = Path(__file__).resolve().parents[2] / 'receipts' / 'phase24'


def a_score(pred, label):
    if pred is None:
        return 0.25
    return 1.0 if pred == label else 0.5 if abs(pred - label) == 1 else 0.0


def bootstrap(diffs, seed=11, n=10000):
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return round(sum(diffs) / len(diffs), 3), round(means[int(0.025 * n)], 3), round(means[int(0.975 * n) - 1], 3)


def main():
    try:
        r = json.loads((REC / 'EVAL_V5.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        print(f'cannot read EVAL_V5.json: {exc}'); return 2
    out = {}
    for s in ('dtest', 'replication'):
        print('==', s)
        out[s] = {}
        for e in ('base', 'v060', 'v5'):
            t = r['sets'][s][e]; c = t['vs_trl_current']
            per = {k: f"{v['exact']}/{v['n']}" for k, v in c['per_level'].items()}
            out[s][e] = dict(exact=c['exact'], within1=c['within1'], mean_A=c['mean_A'], no_trl_in_text=t['no_trl_in_text']['mean_A'],
                             vs_trl_begin=t['vs_trl_begin']['mean_A'], exact_per_level=per)
            print(e, 'exact', c['exact'], 'within1', c['within1'], '| no-TRL-text', t['no_trl_in_text']['mean_A'],
                  '| vs begin', t['vs_trl_begin']['mean_A'])
            print('   ', per)
        cases = [v for k, v in r['cases'].items() if k.startswith(s + '/')]
        for other in ('v060', 'base'):
            diff = [a_score(c['v5'], c['label']) - a_score(c[other], c['label']) for c in cases]
            out[s][f'v5_minus_{other}'] = bootstrap(diff)
            print(s, 'v5 -', other, out[s][f'v5_minus_{other}'])
    try:
        (REC / 'BREAKDOWN_V5.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    except OSError as exc:
        print(f'cannot write BREAKDOWN_V5.json: {exc}'); return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
