"""Phase 23 integration parity: compare the end-to-end v0.6.0-tp engine run with the offline head's predictions.

Reads receipts/phase23/v060/{test,e,f}/<case>.json (harness output) and receipts/phase23/TEST_RESULT.json
(offline 'new_scope' predictions, made before the engine existed). This is a wiring check, not a model selection:
the test set was spent by the single evaluation in tp_eval_text.py, and nothing here feeds back into the head.
Writes receipts/phase23/V060_PARITY.json and prints mismatches with their routes. Exit 0 on success, 2 on missing input.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / 'receipts' / 'phase23' / 'v060'
SETS = {'test': 'techport_test', 'e': 'usgs_batch_e', 'f': 'usgs_batch_f'}


def a_score(pred, label):
    if pred is None:
        return 0.25
    return 1.0 if pred == label else 0.5 if abs(pred - label) == 1 else 0.0


def main():
    try:
        offline = json.loads((ROOT / 'receipts' / 'phase23' / 'TEST_RESULT.json').read_text(encoding='utf-8'))['cases']
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps(dict(error=f'cannot read TEST_RESULT.json: {exc}'))); return 2
    report = dict(sets={}, mismatches=[], missing=[])
    for short, set_name in SETS.items():
        stats = dict(cases=0, agree=0, a_engine=0.0, a_offline=0.0, failed=0)
        for key, ref in offline.items():
            if not key.startswith(set_name + '/'):
                continue
            case = key.split('/', 1)[1]
            path = RUN_DIR / short / f'{case}.json'
            try:
                run = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                report['missing'].append(dict(case=key, error=str(exc))); continue
            row, diag = run.get('row', {}), run.get('diag') or {}
            pred = row.get('predicted_trl')
            stats['cases'] += 1
            stats['failed'] += row.get('status') not in ('completed', 'abstained')
            stats['a_engine'] += a_score(pred, ref['label'])
            stats['a_offline'] += a_score(ref['new_scope'], ref['label'])
            if pred == ref['new_scope']:
                stats['agree'] += 1
            else:
                report['mismatches'].append(dict(case=key, label=ref['label'], offline=ref['new_scope'], engine=pred,
                                                 status=row.get('status'), route=diag.get('route'), error=row.get('error')))
        n = max(stats['cases'], 1)
        stats['a_engine'] = round(stats['a_engine'] / n, 4); stats['a_offline'] = round(stats['a_offline'] / n, 4)
        report['sets'][set_name] = stats
    out = ROOT / 'receipts' / 'phase23' / 'V060_PARITY.json'
    try:
        out.write_text(json.dumps(report, indent=1), encoding='utf-8')
    except OSError as exc:
        print(json.dumps(dict(error=f'cannot write {out}: {exc}'))); return 2
    print(json.dumps(report['sets'], indent=1))
    for m in report['mismatches']:
        print('MISMATCH', m)
    print('missing', len(report['missing']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
