"""Phase 23: split the TechPort pool into a frozen TEST set and a TRAIN set, and write kit request files for both.

Run: python tp_freeze.py          (needs pypdfium2; refuses to run twice)
Rules (fixed before any engine run on these documents; labels are NASA's TechPort fields, never edited):
- Readable PDF, <= 300 pages, >= 500 text characters in the first 5 pages; otherwise skipped with the reason.
- Split by technology group (tp_pool.group_key), seeded: for each level of trl_current, the test set takes
  min(20, half of that level's groups, rounded down) groups; every other group is TRAIN. A group whose documents carry
  different trl_current values is assigned by its first document's level, and all its documents follow it.
- Primary label: trl_current (NASA's TRL for the completed project). Also stored: trl_begin, trl_end. Both are scored.
- Request: target = project title without Phase I/II; intended application fixed text; environment from the NASA
  taxonomy area. Writes build/phase23/requests_{test,train}/tp<projectId>.json and receipts/phase23/tp_{test,train}_protocol.json
  (+ .sha256 of each protocol).
"""
import base64, hashlib, json, random, re, sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
REC = KIT / 'receipts' / 'phase23'
POOL = KIT / 'build' / 'phase23' / 'pool'
SEED = 2317
TEST_PER_LEVEL = 20


def target_of(title):
    t = re.sub(r',?\s*\bphase\s*(i{1,3}|[123])\b', '', title, flags=re.I)
    return re.sub(r'\s+', ' ', t).strip(' ,-')[:200] or title[:200]


def main():
    import pypdfium2 as pdfium
    for name in ('tp_test_protocol.json', 'tp_train_protocol.json'):
        if (REC / name).exists():
            raise SystemExit(f'{name} exists: the split is frozen already')
    try:
        pool = json.loads((REC / 'pool.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read pool.json: {e}')
    ok, skipped = [], []
    for c in pool['cases']:
        p = POOL / c['pdf']
        try:
            doc = pdfium.PdfDocument(str(p))
            n = len(doc)
            chars = sum(len(doc[i].get_textpage().get_text_range()) for i in range(min(n, 5)))
            doc.close()
        except Exception as e:  # pdfium raises its own error types
            skipped.append((c['project_id'], f'unreadable: {type(e).__name__}')); continue
        if n > 300 or chars < 500:
            skipped.append((c['project_id'], f'pages {n}, chars {chars}')); continue
        ok.append(dict(c, page_count=n))
    groups = defaultdict(list)
    for c in ok:
        groups[c['group']].append(c)
    by_level = defaultdict(list)
    for g, cs in groups.items():
        by_level[cs[0]['trl_current']].append(g)
    rng = random.Random(SEED)
    test_groups = set()
    for lvl in range(1, 10):
        gs = sorted(by_level[lvl]); rng.shuffle(gs)
        test_groups.update(gs[:min(TEST_PER_LEVEL, len(gs) // 2)])
    out = {'test': [], 'train': []}
    for split in out:
        (KIT / 'build' / 'phase23' / f'requests_{split}').mkdir(parents=True, exist_ok=True)
    for c in ok:
        split = 'test' if c['group'] in test_groups else 'train'
        name = f"tp{c['project_id']}"
        try:
            data = (POOL / c['pdf']).read_bytes()
        except OSError as e:
            skipped.append((c['project_id'], f'cannot read: {e}')); continue
        sha = hashlib.sha256(data).hexdigest()
        target = target_of(c['title'])
        env = f"NASA applications in {c['tx_title']}" if c['tx_title'] else 'NASA mission applications'
        case = dict(case_id=f'CASE-{name}', schema_version='apctt-pdf-example-v1', checklist_version='APCTT-2026-CHECKLIST-v1',
                    input_profile='pdf_report', assessment_as_of=None, title=c['title'][:200],
                    intended_application='Assess evidence for the named technology', intended_environment=env,
                    assessment_target=dict(target_id=f'T-{name}'.upper(), type='technology', description=target),
                    documents=[dict(document_id='D1', title=(c['doc_title'] or c['title'])[:200],
                                    document_date=str(c['end_year'] or c['start_year'] or ''), language='en', format='pdf',
                                    sha256=sha, content_base64=base64.b64encode(data).decode())])
        try:
            (KIT / 'build' / 'phase23' / f'requests_{split}' / f'{name}.json').write_text(
                json.dumps(dict(case=case, request_id=f'req-{name}')), encoding='utf-8')
        except OSError as e:
            skipped.append((c['project_id'], f'cannot write request: {e}')); continue
        out[split].append(dict(name=name, reference_trl=c['trl_current'], trl_begin=c['trl_begin'], trl_end=c['trl_end'],
                               group=c['group'], project_id=c['project_id'], file_id=c['file_id'], pdf_sha256=sha,
                               doc_kind=c['doc_kind'], doc_title=c['doc_title'], program=c['program'], tx=c['tx'],
                               page_count=c['page_count'], target=target, intended_environment=env, title=c['title']))
    for split, cases in out.items():
        proto = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), split=split, seed=SEED,
                     label_origin='NASA TechPort project fields (trlCurrent primary; trlBegin/trlEnd stored); set by NASA, '
                                  'not by the team; no label edited; frozen before any engine run on these documents',
                     n=len(cases), cases=cases, skipped=skipped if split == 'test' else [])
        text = json.dumps(proto, indent=1)
        try:
            (REC / f'tp_{split}_protocol.json').write_text(text, encoding='utf-8')
            (REC / f'tp_{split}_protocol.sha256').write_text(hashlib.sha256(text.encode()).hexdigest(), encoding='utf-8')
        except OSError as e:
            raise SystemExit(f'cannot write protocol: {e}')
        lv = defaultdict(int)
        for c in cases:
            lv[c['reference_trl']] += 1
        print(split, len(cases), dict(sorted(lv.items())), flush=True)
    print('skipped', len(skipped), skipped[:10])


if __name__ == '__main__':
    main()
