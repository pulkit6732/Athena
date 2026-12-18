"""Phase 25: match completed TechPort projects (NASA-assigned trlCurrent) to NTRS reports by title. No download, no Athena.

Run: python ntrs_match.py <levels e.g. 7,8,9> <out.json>
Match rule (fixed before any engine run):
- query NTRS with the project title (Phase/SBIR words removed);
- among the top 10 hits keep those with public PDF download, distribution PUBLIC, publication year in
  [startYear-1, endYear+3];
- score = token Jaccard(project title, report title) on content words; accept the best hit only if score >= 0.5.
Label = the project's trlCurrent from TechPort (NASA), never a judgement about the report.
"""
import json, re, sys, time, urllib.parse, urllib.request, urllib.error
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
TP = KIT.parent / 'TECHPORT'
STOP = set('a an the of for and in on to with by from at as using via based system systems technology technologies development demonstration nasa phase sbir sttr i ii iii'.split())
MIN_SCORE = 0.5


def words(t):
    return {w for w in re.findall(r'[a-z0-9]+', (t or '').lower()) if w not in STOP and len(w) > 1}


def jacc(a, b):
    a, b = words(a), words(b)
    return len(a & b) / len(a | b) if a and b else 0.0


def search(q):
    url = 'https://ntrs.nasa.gov/api/citations/search?' + urllib.parse.urlencode({'q': q, 'rows': 10})
    for wait in (2, 10, 30):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'research-client/1.0'})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode('utf-8')).get('results') or []
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            time.sleep(wait)
    return None


def pdf_link(hit):
    for d in hit.get('downloads') or []:
        if (d.get('mimetype') == 'application/pdf') and (d.get('links') or {}).get('pdf'):
            return 'https://ntrs.nasa.gov' + d['links']['pdf']
    return None


def year(hit):
    for k in ('publications',):
        for p in hit.get(k) or []:
            m = re.match(r'(\d{4})', str(p.get('publicationDate') or ''))
            if m:
                return int(m.group(1))
    m = re.match(r'(\d{4})', str(hit.get('submittedDate') or ''))
    return int(m.group(1)) if m else None


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: ntrs_match.py <levels> <out.json>')
    levels = {int(x) for x in sys.argv[1].split(',')}
    out_path = Path(sys.argv[2])
    projects = []
    for f in sorted((TP / 'raw').glob('*.json')):
        try:
            p = json.loads(f.read_text(encoding='utf-8'))['project']
        except (OSError, ValueError, KeyError):
            continue
        if p.get('status') == 'Completed' and p.get('trlCurrent') in levels and p.get('trlBegin') in range(1, 10):
            projects.append(p)
    rows, failed = [], []
    for i, p in enumerate(projects):
        q = re.sub(r'\b(phase\s*(i{1,3}|[123])|sbir|sttr)\b', ' ', p.get('title') or '', flags=re.I).strip()
        hits = search(q)
        time.sleep(1.0)
        if hits is None:
            failed.append(p['projectId']); continue
        y0, y1 = (p.get('startYear') or 0) - 1, (p.get('endYear') or 9999) + 3
        best = None
        for h in hits:
            link, y = pdf_link(h), year(h)
            if not link or h.get('distribution') != 'PUBLIC' or y is None or not (y0 <= y <= y1):
                continue
            s = jacc(q, h.get('title'))
            if best is None or s > best['score']:
                best = dict(ntrs_id=h.get('id'), ntrs_title=h.get('title'), year=y, pdf=link, score=round(s, 3),
                            sti_type=h.get('stiType'), copyright=(h.get('copyright') or {}).get('determinationType'))
        rows.append(dict(project_id=p['projectId'], title=p.get('title'), trl_begin=p.get('trlBegin'),
                         trl_current=p.get('trlCurrent'), start_year=p.get('startYear'), end_year=p.get('endYear'),
                         match=best if best and best['score'] >= MIN_SCORE else None, best_rejected=best if best and best['score'] < MIN_SCORE else None))
        if i % 25 == 0:
            print(i, len(projects), flush=True)
    try:
        out_path.write_text(json.dumps(dict(rule=__doc__, min_score=MIN_SCORE, failed=failed, rows=rows), indent=1), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {out_path}: {e}')
    from collections import Counter
    print('matched per level', sorted(Counter(r['trl_current'] for r in rows if r['match']).items()),
          'projects per level', sorted(Counter(r['trl_current'] for r in rows).items()), 'failed', len(failed))


if __name__ == '__main__':
    main()
