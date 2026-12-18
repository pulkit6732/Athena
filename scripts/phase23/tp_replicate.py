"""Phase 23: a second, fresh TechPort set (REPLICATION) for re-measuring the already-chosen TRL head v4.

Run: python tp_replicate.py          (needs pypdfium2 and network; refuses to run twice)
Why: the frozen TEST set was spent by the single evaluation in tp_eval_text.py. This set re-measures the same, unchanged
head on documents that took no part in pooling, training, selection or testing. Nothing measured on it may change the head.
Rules (fixed before any engine run on these documents; labels are NASA's TechPort fields, never edited):
- Same eligibility as tp_pool.candidates (Completed, trlBegin/trlCurrent in 1..9, public PDF, one document per project).
- Excluded: every project in pool.json, and every technology group (tp_pool.group_key) of any pool project, so no
  technology seen in train or test can appear here.
- One project per group (the lowest projectId), then per level of trlCurrent a seeded sample of up to PER_LEVEL groups.
- Same readability rule and request format as tp_freeze (imported, not copied).
Writes build/phase23/requests_rep/tp<projectId>.json and receipts/phase23/tp_rep_protocol.json (+ .sha256).
"""
import base64, hashlib, json, random, sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tp_pool  # noqa: E402
from tp_freeze import target_of  # noqa: E402

KIT = tp_pool.KIT
REC = KIT / 'receipts' / 'phase23'
PDF_DIR = KIT / 'build' / 'phase23' / 'pool_rep'
REQ_DIR = KIT / 'build' / 'phase23' / 'requests_rep'
SEED = 4923
PER_LEVEL = 15


def readable(path):
    import pypdfium2 as pdfium
    try:
        doc = pdfium.PdfDocument(str(path))
        n = len(doc)
        chars = sum(len(doc[i].get_textpage().get_text_range()) for i in range(min(n, 5)))
        doc.close()
    except Exception as e:  # pdfium raises its own error types
        return None, f'unreadable: {type(e).__name__}'
    if n > 300 or chars < 500:
        return None, f'pages {n}, chars {chars}'
    return n, None


def main():
    proto_path = REC / 'tp_rep_protocol.json'
    if proto_path.exists():
        raise SystemExit('tp_rep_protocol.json exists: the replication set is frozen already')
    try:
        pool = json.loads((REC / 'pool.json').read_text(encoding='utf-8'))['cases']
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(f'cannot read pool.json: {e}')
    used_ids = {c['project_id'] for c in pool}
    used_groups = {c['group'] for c in pool}
    fresh = [r for r in tp_pool.candidates() if r['project_id'] not in used_ids and r['group'] not in used_groups]
    first = {}
    for r in sorted(fresh, key=lambda r: r['project_id']):
        first.setdefault(r['group'], r)
    by = defaultdict(list)
    for r in first.values():
        by[r['trl_current']].append(r)
    rng = random.Random(SEED)
    order = {}
    for lvl in range(1, 10):
        rows = sorted(by[lvl], key=lambda r: r['project_id']); rng.shuffle(rows)
        order[lvl] = rows
        print('TRL', lvl, 'fresh groups', len(rows), flush=True)
    try:
        PDF_DIR.mkdir(parents=True, exist_ok=True); REQ_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f'cannot create output folders: {e}')
    cases, skipped = [], []
    for lvl in range(1, 10):
        taken = 0
        for r in order[lvl]:  # walk the seeded order; unreadable or missing documents are skipped and recorded
            if taken >= PER_LEVEL:
                break
            dest = PDF_DIR / f"{r['project_id']}_{r['file_id']}.pdf"
            try:
                if not dest.exists():
                    body = tp_pool.fetch(r['file_id'])
                    if body is None:
                        skipped.append((r['project_id'], 'download failed')); continue
                    tmp = dest.with_suffix('.tmp'); tmp.write_bytes(body); tmp.replace(dest)
                data = dest.read_bytes()
            except OSError as e:
                skipped.append((r['project_id'], f'cannot store: {e}')); continue
            pages, why = readable(dest)
            if why:
                skipped.append((r['project_id'], why)); continue
            name = f"tp{r['project_id']}"
            sha = hashlib.sha256(data).hexdigest()
            target = target_of(r['title'])
            env = f"NASA applications in {r['tx_title']}" if r['tx_title'] else 'NASA mission applications'
            case = dict(case_id=f'CASE-{name}', schema_version='apctt-pdf-example-v1', checklist_version='APCTT-2026-CHECKLIST-v1',
                        input_profile='pdf_report', assessment_as_of=None, title=r['title'][:200],
                        intended_application='Assess evidence for the named technology', intended_environment=env,
                        assessment_target=dict(target_id=f'T-{name}'.upper(), type='technology', description=target),
                        documents=[dict(document_id='D1', title=(r['doc_title'] or r['title'])[:200],
                                        document_date=str(r['end_year'] or r['start_year'] or ''), language='en', format='pdf',
                                        sha256=sha, content_base64=base64.b64encode(data).decode())])
            try:
                (REQ_DIR / f'{name}.json').write_text(json.dumps(dict(case=case, request_id=f'req-{name}')), encoding='utf-8')
            except OSError as e:
                skipped.append((r['project_id'], f'cannot write request: {e}')); continue
            cases.append(dict(name=name, reference_trl=r['trl_current'], trl_begin=r['trl_begin'], trl_end=r['trl_end'],
                              group=r['group'], project_id=r['project_id'], file_id=r['file_id'], pdf_sha256=sha,
                              doc_kind=r['doc_kind'], doc_title=r['doc_title'], program=r['program'], tx=r['tx'],
                              page_count=pages, target=target, intended_environment=env, title=r['title']))
            taken += 1
        print('TRL', lvl, 'taken', taken, flush=True)
    proto = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), split='replication', seed=SEED, per_level=PER_LEVEL,
                 label_origin='NASA TechPort project fields (trlCurrent primary; trlBegin/trlEnd stored); set by NASA, '
                              'not by the team; no label edited; frozen before any engine run on these documents',
                 exclusion='no project and no technology group of pool.json (train+test)',
                 n=len(cases), cases=cases, skipped=skipped)
    text = json.dumps(proto, indent=1)
    try:
        proto_path.write_text(text, encoding='utf-8')
        (REC / 'tp_rep_protocol.sha256').write_text(hashlib.sha256(text.encode()).hexdigest(), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write protocol: {e}')
    lv = defaultdict(int)
    for c in cases:
        lv[c['reference_trl']] += 1
    print('replication', len(cases), dict(sorted(lv.items())), 'skipped', len(skipped), flush=True)


if __name__ == '__main__':
    main()
