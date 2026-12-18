"""E3 (phase 21): document-structure features for a non-technical-document detector, from request files (CPU only).

Positives: batch N (requests_n) + the phase-19 exam's non-technical cases. Negatives: every real report request of harness s21 ('orig'),
batches D, E, F. Per case (all documents' pages): section headings of research reports, measured quantities, captions, strategy/plan
language, length. Writes one JSON row per case for nontech_fit.py.
Run (pinned base, node1): python nontech_features.py OUT.json
"""
import base64, json, re, sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
HEAD = re.compile(r'(?im)^\s*(?:\d+(?:\.\d+)*\.?\s+)?(methods?|methodology|results|discussion|study area|data collection|calibration|'
                  r'model (?:development|calibration|construction)|approach|conclusions?|summary of results|validation)\s*$')
QUANT = re.compile(r'\b\d+(?:[.,]\d+)?\s?(?:percent|%|m|km|ft|feet|mi|miles|cm|mm|m3/s|ft3/s|cubic|mg/l|µg/l|ug/l|kg|tons?|acres|'
                   r'hectares|days?|years?|meters|metres|inches|degrees|°c|ppm|ppb|cfs)\b', re.I)
CAPTION = re.compile(r'(?m)^\s*(?:Table|Figure)\s+\d+[.\-]')
PLAN = re.compile(r'\b(will|should|must|priorit\w*|goals?|objectives?|strateg\w*|vision|stakeholders?|workshop\w*|participants?|'
                  r'recommend\w*|opportunit\w*|partners?\w*|actionable|framework|mission)\b', re.I)
WORD = re.compile(r'[A-Za-z]{3,}')


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def pages(case):
    import pypdfium2 as pdfium
    out = []
    for d in case['documents']:
        try:
            doc = pdfium.PdfDocument(base64.b64decode(d['content_base64']))
        except Exception as e:  # bad base64 or PdfiumError: record as empty, the detector must not crash on it
            print('unreadable document', case.get('case_id'), d.get('document_id'), e, flush=True); continue
        out += [doc[i].get_textpage().get_text_range() for i in range(len(doc))]
    return out


def features(texts):
    full = '\n'.join(texts); words = max(1, len(WORD.findall(full))); n = max(1, len(texts))
    return dict(pages=len(texts), chars_per_page=len(full) / n, headings=len(set(m.group(1).lower() for m in HEAD.finditer(full))),
                quant_per_kw=1000 * len(QUANT.findall(full)) / words, captions_per_page=len(CAPTION.findall(full)) / n,
                plan_per_kw=1000 * len(PLAN.findall(full)) / words,
                pages_with_quant=sum(bool(QUANT.search(t)) for t in texts) / n)


def jobs():
    out = [(f'N:{p.stem}', 1, p) for p in sorted((KIT / 'build/phase20/requests_n').glob('*.json'))]
    exam = read(KIT / 'receipts/phase19/exam_protocol.json')
    out += [(f'X:{c["name"]}', 1, KIT / 'build/phase19/exam' / f'{c["name"]}.json') for c in exam['cases'] if c['kind'] == 'hard_nontech']
    out += [(f'R:{c["name"]}', 0, KIT / 'build/phase20/harness_s21' / f'{c["name"]}.json')
            for c in read(KIT / 'receipts/phase20/harness_s21.json')['cases'] if c['kind'] == 'orig']
    for b in ('d', 'e', 'f'):
        out += [(f'{b.upper()}:{p.stem}', 0, p) for p in sorted((KIT / f'build/phase20/requests_{b}').glob('*.json'))]
    return out


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: nontech_features.py OUT.json')
    rows = {}
    for key, label, path in jobs():
        rows[key] = dict(label=label, **features(pages(read(path)['case'])))
    try:
        Path(sys.argv[1]).write_text(json.dumps(rows, indent=1), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {sys.argv[1]}: {e}')
    print('wrote', len(rows), 'cases;', sum(r['label'] for r in rows.values()), 'non-technical')


if __name__ == '__main__':
    main()
