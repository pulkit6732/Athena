"""Phase 24 integration parity: the end-to-end 0.7.0-desc engine against the offline v5 predictions (EVAL_V5.json 'v5').

Reads receipts/phase24/v070/{dtest,rep}/<case>.json and receipts/phase24/EVAL_V5.json. A wiring check, not a selection.
Writes receipts/phase24/V070_PARITY.json. Exit 0 on success, 2 on unreadable input or unwritable output.
"""
import json
import sys
from pathlib import Path

REC = Path(__file__).resolve().parents[2] / 'receipts' / 'phase24'
SETS = {'dtest': 'dtest', 'replication': 'rep'}


def main():
    try:
        offline = json.loads((REC / 'EVAL_V5.json').read_text(encoding='utf-8'))['cases']
    except (OSError, ValueError, KeyError) as exc:
        print(f'cannot read EVAL_V5.json: {exc}'); return 2
    report = dict(sets={}, mismatches=[], missing=[])
    for set_name, folder in SETS.items():
        stats = dict(cases=0, agree=0, failed=0)
        for key, ref in offline.items():
            if not key.startswith(set_name + '/'):
                continue
            case = key.split('/', 1)[1]
            try:
                run = json.loads((REC / 'v070' / folder / f'{case}.json').read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                report['missing'].append(dict(case=key, error=str(exc))); continue
            row = run.get('row', {})
            pred = row.get('predicted_trl')
            stats['cases'] += 1
            stats['failed'] += row.get('status') not in ('completed', 'abstained')
            if pred == ref['v5']:
                stats['agree'] += 1
            else:
                report['mismatches'].append(dict(case=key, label=ref['label'], offline=ref['v5'], engine=pred, status=row.get('status'),
                                                 route=(run.get('diag') or {}).get('route'), error=row.get('error')))
        report['sets'][set_name] = stats
    try:
        (REC / 'V070_PARITY.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    except OSError as exc:
        print(f'cannot write V070_PARITY.json: {exc}'); return 2
    print(json.dumps(report['sets']))
    for m in report['mismatches'][:20]:
        print('MISMATCH', m)
    print('missing', len(report['missing']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
