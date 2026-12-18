"""Phase 23: pick and download a TechPort document pool with NASA-assigned TRLs (no team labels involved).

Run: python tp_pool.py [per_level_cap]       (resumable; writes build/phase23/pool/<projectId>_<fileId>.pdf
                                              and receipts/phase23/pool.json)
Pool rules (fixed before any engine run):
- TechPort projects with status Completed, trlBegin and trlCurrent both in 1..9, at least one public PDF library item.
- One document per project: a non-'briefing chart' document when the project has one, else its briefing chart.
- Projects are grouped by normalised title (Phase I / Phase II / Phase III of one technology share a group) so a later
  train/test split can never put the same technology on both sides.
- Per level of trlCurrent: every project when the level is rare, else a seeded random sample of per_level_cap.
Nothing here reads Athena outputs.
"""
import json, random, re, sys, time, urllib.error, urllib.request
from collections import defaultdict
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
TP = KIT.parent / 'TECHPORT'
OUT = KIT / 'build' / 'phase23' / 'pool'
REC = KIT / 'receipts' / 'phase23'
MAX_BYTES = 50 * 1024 * 1024
SEED = 23


def group_key(title):
    t = re.sub(r'\bphase\s*(i{1,3}|[123])\b', ' ', (title or '').lower())
    t = re.sub(r'\b(sbir|sttr)\b', ' ', t)
    return re.sub(r'[^a-z0-9]+', ' ', t).strip()


def pick_doc(p):
    items = [li for li in (p.get('libraryItems') or []) if not li.get('internalOnly')
             and str((li.get('file') or {}).get('fileExtension', '')).lower() == 'pdf' and (li.get('file') or {}).get('fileId')]
    if not items:
        return None
    other = [li for li in items if 'briefing chart' not in (li.get('title') or '').lower()]
    li = (other or items)[0]
    return dict(file_id=li['file']['fileId'], doc_title=li.get('title') or '', size=li['file'].get('fileSize') or 0,
                doc_kind='other' if other else 'briefing_chart')


def candidates():
    out = []
    for f in sorted((TP / 'raw').glob('*.json')):
        try:
            p = json.loads(f.read_text(encoding='utf-8'))['project']
        except (OSError, ValueError, KeyError):
            continue
        b, c = p.get('trlBegin'), p.get('trlCurrent')
        if p.get('status') != 'Completed' or b not in range(1, 10) or c not in range(1, 10):
            continue
        d = pick_doc(p)
        if not d or d['size'] > MAX_BYTES:
            continue
        out.append(dict(project_id=p['projectId'], title=p.get('title') or '', group=group_key(p.get('title')),
                        trl_begin=b, trl_current=c, trl_end=p.get('trlEnd'),
                        program=((p.get('program') or {}).get('acronymOrTitle') or ''),
                        tx=((p.get('primaryTx') or {}).get('code') or ''), tx_title=((p.get('primaryTx') or {}).get('title') or ''),
                        start_year=p.get('startYear'), end_year=p.get('endYear'),
                        description=re.sub(r'<[^>]+>', ' ', p.get('description') or '')[:1500], **d))
    return out


def fetch(fid):
    for wait in (1, 5, 20):
        try:
            req = urllib.request.Request(f'https://techport.nasa.gov/api/file/{fid}', headers={'User-Agent': 'athena-research/1.0'})
            with urllib.request.urlopen(req, timeout=90) as r:
                body = r.read(MAX_BYTES + 1)
            return body if body.startswith(b'%PDF') and len(body) <= MAX_BYTES else None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(wait)
    return None


def main():
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    rows = candidates()
    by = defaultdict(list)
    for r in rows:
        by[r['trl_current']].append(r)
    rng = random.Random(SEED)
    chosen = []
    for lvl in range(1, 10):
        pool = sorted(by[lvl], key=lambda r: r['project_id'])
        rng.shuffle(pool)
        chosen += pool[:cap]
        print('TRL', lvl, 'available', len(by[lvl]), 'chosen', min(cap, len(pool)), flush=True)
    try:
        OUT.mkdir(parents=True, exist_ok=True); REC.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f'cannot create output folders: {e}')
    def one(r):
        dest = OUT / f"{r['project_id']}_{r['file_id']}.pdf"
        try:
            if not dest.exists():
                body = fetch(r['file_id'])
                if body is None:
                    return None
                tmp = dest.with_suffix('.tmp'); tmp.write_bytes(body); tmp.replace(dest)
        except OSError as e:
            print('cannot store', dest.name, e, flush=True)
            return None
        return dict(r, pdf=dest.name)

    from concurrent.futures import ThreadPoolExecutor
    got = []
    with ThreadPoolExecutor(6) as ex:
        for i, res in enumerate(ex.map(one, chosen)):
            if res is not None:
                got.append(res)
            if i % 100 == 0:
                print(i, 'of', len(chosen), flush=True)
    try:
        (REC / 'pool.json').write_text(json.dumps(dict(source='NASA TechPort public API, project TRL fields set by NASA',
                                                       seed=SEED, cap=cap, n=len(got), cases=got), indent=1), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write pool.json: {e}')
    print('pool', len(got), 'documents', flush=True)


if __name__ == '__main__':
    main()
