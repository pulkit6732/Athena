"""Phase 24: a TechPort project-DESCRIPTION set with NASA-assigned TRLs, built to reach TRL 1, 8 and 9 (no unused PDFs remain).

Run: python tp_desc.py            (needs fpdf2 and pypdfium2; refuses to run twice; no network)
Why: every TechPort project at TRL 1/8/9 with a public PDF was already used in phase 23, but many completed projects carry no
PDF and do carry a NASA-written description. That text and NASA's trlCurrent are real; nothing here is invented.
Rules (fixed before any engine run on these documents):
- Completed projects, trlCurrent in 1..9, description >= MIN_WORDS words after HTML is stripped.
- Excluded: every project of phase 23 (pool.json, tp_rep_protocol.json) and every technology group of those projects.
- One project per group (lowest projectId).
- Per level: all groups when the level has <= CAP_RARE groups, else a seeded sample of CAP groups.
- Split by group, seeded: half of each level's groups (rounded down) go to DTEST, the rest to DTRAIN.
- Document = a plain PDF holding exactly the project title and the description text (characters outside Latin-1 replaced:
  the PDF core font has no others). The PDF says nothing else: no TRL, no label, no added words.
- Leak flag: a description that names a TRL number (e.g. 'TRL 6', 'readiness level of 6') is flagged 'states_trl'.
  Results are reported for all cases and for the unflagged ones.
Writes build/phase24/{pdf,requests_dtest,requests_dtrain}/ and receipts/phase24/desc_{dtest,dtrain}_protocol.json (+ .sha256).
"""
import base64, hashlib, html, json, random, re, sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase23'))
from tp_pool import TP, group_key  # noqa: E402
from tp_freeze import target_of  # noqa: E402

KIT = Path(__file__).resolve().parents[2]
REC23 = KIT / 'receipts' / 'phase23'
REC = KIT / 'receipts' / 'phase24'
BUILD = KIT / 'build' / 'phase24'
SEED = 2424
MIN_WORDS = 150
CAP = 70
CAP_RARE = 200
STATES_TRL = re.compile(r'(?i)\bTRL\s*[-=:]?\s*\(?\d|readiness\s+level\s*(?:of|at|to|is)?\s*\(?\d')
ASCII_FOR = {'‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '-', '•': '*',
             '…': '...', ' ': ' ', '™': '(TM)', '−': '-', 'µ': 'u'}


def clean(text):
    t = html.unescape(re.sub(r'<[^>]+>', ' ', text or ''))
    t = ''.join(ASCII_FOR.get(ch, ch) for ch in t)
    t = t.encode('latin-1', 'replace').decode('latin-1')
    return re.sub(r'[ \t]+', ' ', re.sub(r'\s*\n\s*', '\n', t)).strip()


def render_pdf(title, body):
    from fpdf import FPDF
    pdf = FPDF(format='A4')
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()
    pdf.set_font('Helvetica', 'B', 13)
    pdf.multi_cell(0, 7, title)
    pdf.ln(3)
    pdf.set_font('Helvetica', size=11)
    for para in body.split('\n'):
        pdf.multi_cell(0, 6, para)
        pdf.ln(2)
    return bytes(pdf.output())


def text_chars(data):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(data)
    try:
        return len(doc), sum(len(doc[i].get_textpage().get_text_range()) for i in range(len(doc)))
    finally:
        doc.close()


def main():
    for name in ('desc_dtest_protocol.json', 'desc_dtrain_protocol.json'):
        if (REC / name).exists():
            raise SystemExit(f'{name} exists: the phase 24 split is frozen already')
    try:
        used = json.loads((REC23 / 'pool.json').read_text(encoding='utf-8'))['cases']
        used += json.loads((REC23 / 'tp_rep_protocol.json').read_text(encoding='utf-8'))['cases']
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(f'cannot read phase 23 sets: {e}')
    used_ids = {c['project_id'] for c in used}
    used_groups = {c['group'] for c in used}
    first = {}
    for f in sorted((TP / 'raw').glob('*.json')):
        try:
            p = json.loads(f.read_text(encoding='utf-8'))['project']
        except (OSError, ValueError, KeyError):
            continue
        c = p.get('trlCurrent')
        if p.get('status') != 'Completed' or c not in range(1, 10) or p.get('projectId') in used_ids:
            continue
        g = group_key(p.get('title'))
        body = clean(p.get('description'))
        if not g or g in used_groups or len(body.split()) < MIN_WORDS:
            continue
        row = dict(project_id=p['projectId'], title=clean(p.get('title'))[:300], group=g, trl_current=c,
                   trl_begin=p.get('trlBegin'), trl_end=p.get('trlEnd'), body=body,
                   program=((p.get('program') or {}).get('acronymOrTitle') or ''),
                   tx_title=((p.get('primaryTx') or {}).get('title') or ''), year=p.get('endYear') or p.get('startYear'))
        if g not in first or row['project_id'] < first[g]['project_id']:
            first[g] = row
    by = defaultdict(list)
    for r in first.values():
        by[r['trl_current']].append(r)
    rng = random.Random(SEED)
    split_of = {}
    for lvl in range(1, 10):
        rows = sorted(by[lvl], key=lambda r: r['project_id']); rng.shuffle(rows)
        rows = rows if len(rows) <= CAP_RARE else rows[:CAP]
        by[lvl] = rows
        for i, r in enumerate(rows):
            split_of[r['project_id']] = 'dtest' if i < len(rows) // 2 else 'dtrain'
        print('TRL', lvl, 'groups kept', len(rows), flush=True)
    try:
        for d in ('pdf', 'requests_dtest', 'requests_dtrain'):
            (BUILD / d).mkdir(parents=True, exist_ok=True)
        REC.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f'cannot create output folders: {e}')
    out, skipped = {'dtest': [], 'dtrain': []}, []
    for lvl in range(1, 10):
        for r in by[lvl]:
            name = f"tpd{r['project_id']}"
            try:
                data = render_pdf(r['title'], r['body'])
                pages, chars = text_chars(data)
            except Exception as e:  # fpdf/pdfium raise their own error types
                skipped.append((r['project_id'], f'render failed: {type(e).__name__}: {e}')); continue
            if chars < 500:
                skipped.append((r['project_id'], f'only {chars} text characters')); continue
            sha = hashlib.sha256(data).hexdigest()
            target = target_of(r['title'])
            env = f"NASA applications in {r['tx_title']}" if r['tx_title'] else 'NASA mission applications'
            case = dict(case_id=f'CASE-{name}', schema_version='apctt-pdf-example-v1', checklist_version='APCTT-2026-CHECKLIST-v1',
                        input_profile='pdf_report', assessment_as_of=None, title=r['title'][:200],
                        intended_application='Assess evidence for the named technology', intended_environment=env,
                        assessment_target=dict(target_id=f'T-{name}'.upper(), type='technology', description=target),
                        documents=[dict(document_id='D1', title=r['title'][:200], document_date=str(r['year'] or ''),
                                        language='en', format='pdf', sha256=sha, content_base64=base64.b64encode(data).decode())])
            split = split_of[r['project_id']]
            try:
                (BUILD / 'pdf' / f'{name}.pdf').write_bytes(data)
                (BUILD / f'requests_{split}' / f'{name}.json').write_text(json.dumps(dict(case=case, request_id=f'req-{name}')),
                                                                          encoding='utf-8')
            except OSError as e:
                skipped.append((r['project_id'], f'cannot write: {e}')); continue
            out[split].append(dict(name=name, reference_trl=r['trl_current'], trl_begin=r['trl_begin'], trl_end=r['trl_end'],
                                   group=r['group'], project_id=r['project_id'], pdf_sha256=sha, words=len(r['body'].split()),
                                   pages=pages, states_trl=bool(STATES_TRL.search(r['body'])), program=r['program'],
                                   target=target, intended_environment=env, title=r['title'], doc_kind='techport_description'))
    for split, cases in out.items():
        proto = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), split=split, seed=SEED,
                     label_origin='NASA TechPort project fields (trlCurrent primary; trlBegin/trlEnd stored); set by NASA, not by '
                                  'the team; no label edited; frozen before any engine run on these documents',
                     document_origin='NASA TechPort project title + description, rendered unchanged to a plain PDF',
                     exclusion='no project and no technology group of phase 23 (pool.json, tp_rep_protocol.json)',
                     n=len(cases), cases=cases, skipped=skipped)
        text = json.dumps(proto, indent=1)
        try:
            (REC / f'desc_{split}_protocol.json').write_text(text, encoding='utf-8')
            (REC / f'desc_{split}_protocol.sha256').write_text(hashlib.sha256(text.encode()).hexdigest(), encoding='utf-8')
        except OSError as e:
            raise SystemExit(f'cannot write protocol: {e}')
        lv, leak = defaultdict(int), defaultdict(int)
        for c in cases:
            lv[c['reference_trl']] += 1; leak[c['reference_trl']] += c['states_trl']
        print(split, len(cases), dict(sorted(lv.items())), 'states_trl', dict(sorted(leak.items())), flush=True)
    print('skipped', len(skipped), skipped[:5])


if __name__ == '__main__':
    main()
