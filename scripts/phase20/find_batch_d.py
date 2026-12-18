"""Find unseen USGS report candidates for batch D (phase 20): the TRL levels the labelled pool lacks (1-3 and 8-9).

Queries the USGS Publications Warehouse API (public, no login) with stage-specific phrases, drops every report already used anywhere
(all protocols, the exam, the public cases), keeps English reports with a PDF link, and writes title, series, year, pages, PDF URL and
abstract for labelling from the abstract BEFORE any model run. Labels are written separately (freeze_batch_d.py), never here.
Run (internet, e.g. a gnodes job): python find_batch_d.py OUT.json
"""
import json, re, ssl, sys, time, urllib.parse, urllib.request
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
API = 'https://pubs.usgs.gov/pubs-services/publication/'
QUERIES = {  # phrase -> stage the phrase usually signals (only a search hint; the label comes from reading the abstract)
    'basic principles': [
        '"theoretical basis" measurement', '"physical principles" new method', 'observations suggest a new technique',
        'hypothesis novel approach detection', '"first observations" instrument concept'],
    'concept': [
        '"conceptual design" monitoring system', '"proposed framework"', '"concept of operations"', '"design concept" sensor',
        '"feasibility study" proposed system'],
    'proof of concept': [
        '"proof of concept"', '"laboratory experiments" new method demonstrate', '"prototype" laboratory test results',
        '"bench-scale"'],
    'qualified final': [
        '"user guide" "version 1.0" validation', '"documentation of" computer program verification', 'sampler "approved for use"',
        '"quality assurance" "standard operating procedure"', '"certified reference material"'],
    'operations': [
        '"years of operation" network', '"operational since"', '"real-time" streamgage network operation',
        '"operational" warning system performance', '"national" program "annual" operation summary'],
}


def get(url, tries=3):
    ctx = ssl.create_default_context()
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'athena-research'}), timeout=60, context=ctx) as r:
                return json.loads(r.read().decode('utf-8'))
        except (OSError, ValueError) as e:
            if k == tries - 1:
                print('failed', url, e, flush=True); return None
            time.sleep(3)


def known():
    seen = set()
    for p in list((KIT / 'receipts').rglob('*protocol*.json')) + [KIT / 'contracts/public-cases.json']:
        try:
            text = p.read_text(encoding='utf-8-sig')
        except OSError as e:  # a skipped protocol would let an already-used report into batch D as "unseen"
            raise SystemExit(f'cannot read {p} for the exclusion list: {e}')
        seen |= set(re.findall(r'pubs\.usgs\.gov/[^"\s]+\.pdf', text))
        seen |= {m.lower() for m in re.findall(r'"(?:name|indexId|index_id)":\s*"([^"]+)"', text)}
    return seen


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit('usage: find_batch_d.py OUT.json [QUERIES.json]   (QUERIES: {stage hint: [phrase, ...]}, default the batch-D set)')
    global QUERIES
    if len(sys.argv) == 3:
        try:
            QUERIES = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
        except (OSError, ValueError) as e:
            raise SystemExit(f'cannot read {sys.argv[2]}: {e}')
    seen, out = known(), {}
    print(len(seen), 'known identifiers excluded', flush=True)
    for stage, qs in QUERIES.items():
        for q in qs:
            d = get(API + '?' + urllib.parse.urlencode(dict(q=q, page_size=40, page_number=1)))
            for r in (d or {}).get('records', []):
                iid = r.get('indexId', '')
                pdf = next((l['url'] for l in r.get('links', []) if l.get('type', {}).get('text') == 'Document' and l.get('url', '').lower().endswith('.pdf')), None)
                abstract = re.sub(r'<[^>]+>', ' ', r.get('docAbstract') or ''); abstract = re.sub(r'\s+', ' ', abstract).strip()
                if (not pdf or iid.lower() in seen or pdf.replace('https://', '') in seen or iid in out or len(abstract) < 300
                        or r.get('language', 'English') not in ('English', None) or r.get('publicationType', {}).get('text') not in ('Report', 'Article')):
                    continue
                pages = re.search(r'(\d+)\s*p\.', r.get('physicalDescription') or '')
                out[iid] = dict(indexId=iid, hint=stage, query=q, title=r.get('title'), series=(r.get('seriesTitle') or {}).get('text'),
                                year=r.get('publicationYear'), pages=int(pages.group(1)) if pages else None, pdf_url=pdf, abstract=abstract[:1500])
            print(stage, '|', q, '|', len(out), flush=True)
            time.sleep(1)
    try:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=1), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {sys.argv[1]}: {e}')
    print('wrote', sys.argv[1], len(out))


if __name__ == '__main__':
    main()
