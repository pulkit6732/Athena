"""Score harness_run.py outputs on the frozen phase-19 exam (83 cases) with the exam's own rule (score_exam.score_case), paired with
the v053 kit-server receipts. The exam is "seen" since phase 19, so this is a regression check, not an estimate.
Run (pinned base): python score_exam_runs.py RUN_DIR [BASE_TAG=v053]
"""
import hashlib, json, sys
from collections import defaultdict
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KIT / 'scripts/phase19'))
from score_exam import score_case, DIFFICULTY  # noqa: E402


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit('usage: score_exam_runs.py RUN_DIR [BASE_TAG]')
    run, base = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) == 3 else 'v053'
    try:
        text = (KIT / 'receipts/phase19/exam_protocol.json').read_text(encoding='utf-8')
        frozen = (KIT / 'receipts/phase19/exam_protocol.sha256').read_text(encoding='utf-8').strip()
    except OSError as e:
        raise SystemExit(f'cannot read the exam protocol: {e}')
    if hashlib.sha256(text.encode()).hexdigest() != frozen:
        raise SystemExit('exam protocol does not match its frozen hash')
    groups = defaultdict(lambda: defaultdict(list)); false = defaultdict(int); issues = 0
    for c in json.loads(text)['cases']:
        new = read(run / f"{c['name']}.json") if (run / f"{c['name']}.json").exists() else {}
        old_f = KIT / f'receipts/phase19/exam_{base}' / f"job_{base}_{c['name']}.json"
        old = read(old_f) if old_f.exists() else {}
        issues += (new.get('row') or {}).get('issues') or 0
        for tag, res in ((base, old.get('result')), ('new', new.get('result'))):
            a = score_case(c, res)
            for g in {'all', DIFFICULTY.get(c['kind'], 'hard'), c['kind']}:  # a set: kind 'easy' is also difficulty 'easy'
                groups[g][tag].append(a)
            if c['kind'] in ('hard_wrong_target', 'hard_nontech', 'hard_synthetic'):
                false[tag] += sum(v == 'met' for v in ((res or {}).get('criterion_status') or {}).values())
    for g, d in groups.items():
        print(f"{g:20s} n={len(d['new']):3d}  {base} {sum(d[base]) / len(d[base]):.3f}  new {sum(d['new']) / len(d['new']):.3f}")
    print(f"false 'met' claims on nothing-to-claim cases: {base} {false[base]}  new {false['new']} | new output issues {issues}")


if __name__ == '__main__':
    main()
