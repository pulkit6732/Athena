"""Phase 25: freeze three new real-data sets before any engine run (PLAN.md). Refuses to run twice.

1. FRESH TechPort PDFs (labels = NASA trlCurrent). Same eligibility as tp_pool.candidates. Excluded: every project and every
   technology group (tp_pool.group_key) already in phase 23 pool (train+test), phase 23 replication, phase 24 DTRAIN/DTEST.
   One project per group (lowest projectId); per level of trlCurrent a seeded order of up to CAP groups; readable documents are
   assigned alternately to T25 (train) and H25 (held-out test). TRL 8 and 9 (1-2 documents exist) all go to H25.
2. NTRS (labels = NASA trlCurrent of the TechPort project matched by ntrs_match.py, score >= 0.5): TRAINING ONLY.
   A match is dropped when its project or group is in H25 or in the replication set.
3. PEER: the NASA NTRS reports published by another hackathon team (github.com/skyparado/APCTT-Hackathon-2026, MIT), with that
   team's own TRL labels ('team judgement from report text'). Never trained on: an outside check whose labels come from a
   different labeller. Abstained labels and cases without a PDF are recorded and not scored.
Writes build/phase25/requests_{t25,h25,ntrs,peer}/*.json and receipts/phase25/{t25,h25,ntrs,peer}_protocol.json (+ .sha256).
Run: python p25_build.py   (Windows venv with pypdfium2; network for TechPort and NTRS)
"""
import base64, hashlib, json, random, re, sys, time, urllib.error, urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase23'))
import tp_pool  # noqa: E402
from tp_freeze import target_of  # noqa: E402
from tp_replicate import readable  # noqa: E402

KIT = tp_pool.KIT
REC = KIT / 'receipts' / 'phase25'
BUILD = KIT / 'build' / 'phase25'
SEED = 2525
CAP = 100
MAX_BYTES = 50 * 1024 * 1024
LABEL_NASA = 'NASA TechPort project field trlCurrent (trlBegin/trlEnd stored); set by NASA, not by the team; never edited'


def read_json(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def write_text(p, text):
    try:
        Path(p).write_text(text, encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {p}: {e}')


def used_sets():
    ids, groups = set(), set()
    for p in ('receipts/phase23/pool.json', 'receipts/phase23/tp_rep_protocol.json',
              'receipts/phase24/desc_dtrain_protocol.json', 'receipts/phase24/desc_dtest_protocol.json'):
        for c in read_json(KIT / p)['cases']:
            ids.add(c['project_id']); groups.add(c['group'])
    return ids, groups


def raw_project(pid):
    try:
        return json.loads((tp_pool.TP / 'raw' / f'{pid}.json').read_text(encoding='utf-8'))['project']
    except (OSError, ValueError, KeyError):
        return None


def fetch_url(url):
    for wait in (2, 10, 30):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'research-client/1.0'})
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read(MAX_BYTES + 1)
            return body if body.startswith(b'%PDF') and len(body) <= MAX_BYTES else None
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(wait)
    return None


def request_for(name, title, target, env, doc_title, date, data, application='Assess evidence for the named technology',
                target_type='technology'):
    sha = hashlib.sha256(data).hexdigest()
    case = dict(case_id=f'CASE-{name}', schema_version='apctt-pdf-example-v1', checklist_version='APCTT-2026-CHECKLIST-v1',
                input_profile='pdf_report', assessment_as_of=None, title=title[:200],
                intended_application=application[:300], intended_environment=env[:300],
                assessment_target=dict(target_id=f'T-{name}'.upper(), type=target_type, description=target[:200]),
                documents=[dict(document_id='D1', title=doc_title[:200], document_date=str(date or ''), language='en',
                                format='pdf', sha256=sha, content_base64=base64.b64encode(data).decode())])
    return dict(case=case, request_id=f'req-{name}'), sha


def store(dest, getter):
    """Return the bytes of dest, downloading with getter() when absent; None when unavailable."""
    try:
        if not dest.exists():
            body = getter()
            if body is None:
                return None
            tmp = dest.with_suffix('.tmp'); tmp.write_bytes(body); tmp.replace(dest)
        return dest.read_bytes()
    except OSError as e:
        print('cannot store', dest.name, e, flush=True)
        return None


def freeze(split, cases, skipped, extra):
    text = json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(), split=split, seed=SEED, n=len(cases),
                           cases=cases, skipped=skipped, **extra), indent=1)
    write_text(REC / f'{split}_protocol.json', text)
    write_text(REC / f'{split}_protocol.sha256', hashlib.sha256(text.encode()).hexdigest())
    lv = defaultdict(int)
    for c in cases:
        lv[c['reference_trl']] += 1
    print(split, len(cases), dict(sorted(lv.items())), 'skipped', len(skipped), flush=True)


def write_request(split, name, req):
    try:
        (BUILD / f'requests_{split}' / f'{name}.json').write_text(json.dumps(req), encoding='utf-8')
        return True
    except OSError as e:
        print('cannot write request', name, e, flush=True)
        return False


def fresh(used_ids, used_groups):
    rows = [r for r in tp_pool.candidates() if r['project_id'] not in used_ids and r['group'] not in used_groups]
    first = {}
    for r in sorted(rows, key=lambda r: r['project_id']):
        first.setdefault(r['group'], r)
    by = defaultdict(list)
    for r in first.values():
        by[r['trl_current']].append(r)
    rng = random.Random(SEED)
    out = {'t25': [], 'h25': []}
    skipped = []
    for lvl in range(1, 10):
        order = sorted(by[lvl], key=lambda r: r['project_id']); rng.shuffle(order)
        taken = 0
        for r in order:
            if taken >= CAP:
                break
            dest = BUILD / 'pdf_tp' / f"{r['project_id']}_{r['file_id']}.pdf"
            data = store(dest, lambda: tp_pool.fetch(r['file_id']))
            if data is None:
                skipped.append((r['project_id'], 'download failed')); continue
            pages, why = readable(dest)
            if why:
                skipped.append((r['project_id'], why)); continue
            split = 'h25' if lvl >= 8 or taken % 2 == 1 else 't25'
            name = f"tp{r['project_id']}"
            target = target_of(r['title'])
            env = f"NASA applications in {r['tx_title']}" if r['tx_title'] else 'NASA mission applications'
            req, sha = request_for(name, r['title'], target, env, r['doc_title'] or r['title'], r['end_year'] or r['start_year'], data)
            if not write_request(split, name, req):
                skipped.append((r['project_id'], 'cannot write request')); continue
            out[split].append(dict(name=name, reference_trl=r['trl_current'], trl_begin=r['trl_begin'], trl_end=r['trl_end'],
                                   group=r['group'], project_id=r['project_id'], file_id=r['file_id'], pdf_sha256=sha,
                                   doc_kind=r['doc_kind'], doc_title=r['doc_title'], program=r['program'], tx=r['tx'],
                                   page_count=pages, target=target, intended_environment=env, title=r['title'],
                                   label_origin='nasa_techport'))
            taken += 1
        print('TRL', lvl, 'fresh groups', len(order), 'taken', taken, flush=True)
    return out, skipped


def ntrs(blocked_ids, blocked_groups):
    match = read_json(REC / 'ntrs_match_89.json')
    cases, skipped = [], []
    for m in match['rows']:
        hit = m.get('match')
        if not hit:
            continue
        p = raw_project(m['project_id'])
        group = tp_pool.group_key(m['title'])
        if m['project_id'] in blocked_ids or group in blocked_groups:
            skipped.append((m['project_id'], 'project or group is in a test set')); continue
        dest = BUILD / 'pdf_ntrs' / f"ntrs{hit['ntrs_id']}.pdf"
        data = store(dest, lambda: fetch_url(hit['pdf']))
        time.sleep(1.0)
        if data is None:
            skipped.append((m['project_id'], 'download failed')); continue
        pages, why = readable(dest)
        if why:
            skipped.append((m['project_id'], why)); continue
        tx_title = ((p or {}).get('primaryTx') or {}).get('title') or ''
        env = f'NASA applications in {tx_title}' if tx_title else 'NASA mission applications'
        name = f"ntrs{hit['ntrs_id']}"
        target = target_of(m['title'])
        req, sha = request_for(name, m['title'], target, env, hit['ntrs_title'], hit['year'], data)
        if not write_request('ntrs', name, req):
            skipped.append((m['project_id'], 'cannot write request')); continue
        cases.append(dict(name=name, reference_trl=m['trl_current'], trl_begin=m['trl_begin'], trl_end=(p or {}).get('trlEnd'),
                          group=group, project_id=m['project_id'], ntrs_id=hit['ntrs_id'], ntrs_title=hit['ntrs_title'],
                          match_score=hit['score'], sti_type=hit['sti_type'], pdf_sha256=sha, page_count=pages, target=target,
                          intended_environment=env, title=m['title'], label_origin='nasa_techport_via_ntrs_title_match'))
    return cases, skipped


def peer():
    src = BUILD / 'peer_src'
    cases, skipped = [], []
    for d in sorted(src.glob('NTRS-*')):
        try:
            case = json.loads((d / 'case.json').read_text(encoding='utf-8'))
            lab = json.loads((d / 'labels.json').read_text(encoding='utf-8'))
        except (OSError, ValueError) as e:
            skipped.append((d.name, f'unreadable case or labels: {e}')); continue
        if lab.get('assessment_status') != 'completed' or lab.get('trl') not in range(1, 10):
            skipped.append((d.name, f"label {lab.get('assessment_status')} {lab.get('abstention_reason')}")); continue
        pdf = d / 'D001.pdf'
        try:
            data = pdf.read_bytes()
        except OSError:
            skipped.append((d.name, 'no PDF in the published repository')); continue
        if not data.startswith(b'%PDF'):
            skipped.append((d.name, 'no PDF in the published repository')); continue
        pages, why = readable(pdf)
        if why:
            skipped.append((d.name, why)); continue
        tgt = case.get('assessment_target') or {}
        doc = (case.get('documents') or [{}])[0]
        name = 'peer' + re.sub(r'[^0-9]', '', d.name)
        req, sha = request_for(name, case.get('title') or d.name, tgt.get('description') or case.get('title') or d.name,
                               case.get('intended_environment') or 'NASA mission applications', doc.get('title') or case.get('title') or '',
                               doc.get('document_date') or '', data,
                               application=case.get('intended_application') or 'Assess evidence for the named technology',
                               target_type=tgt.get('type') if tgt.get('type') in ('technology', 'component', 'subsystem', 'system') else 'technology')
        if not write_request('peer', name, req):
            skipped.append((d.name, 'cannot write request')); continue
        cases.append(dict(name=name, reference_trl=lab['trl'], trl_begin=None, group='peer:' + d.name, ntrs_case=d.name,
                          pdf_sha256=sha, page_count=pages, labelled_by_team=True, label_origin=lab.get('label_origin'),
                          heldout_in_source=d.parent.name == 'heldout' or 'held-out' in (lab.get('label_origin') or '')))
    return cases, skipped


def main():
    for s in ('t25', 'h25', 'ntrs', 'peer'):
        if (REC / f'{s}_protocol.json').exists():
            raise SystemExit(f'{s}_protocol.json exists: phase 25 sets are frozen already')
    try:
        for s in ('requests_t25', 'requests_h25', 'requests_ntrs', 'requests_peer', 'pdf_tp', 'pdf_ntrs'):
            (BUILD / s).mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f'cannot create output folders: {e}')
    used_ids, used_groups = used_sets()
    out, skipped = fresh(used_ids, used_groups)
    extra = dict(label_origin=LABEL_NASA, cap_groups_per_level=CAP,
                 exclusion='no project and no technology group of phase 23 pool/replication or phase 24 DTRAIN/DTEST',
                 assignment='alternate T25/H25 in the seeded order per level; TRL 8-9 all to H25')
    freeze('t25', out['t25'], skipped, extra)
    freeze('h25', out['h25'], skipped, extra)
    rep = read_json(KIT / 'receipts/phase23/tp_rep_protocol.json')['cases']
    blocked_ids = {c['project_id'] for c in out['h25'] + rep}
    blocked_groups = {c['group'] for c in out['h25'] + rep}
    nc, ns = ntrs(blocked_ids, blocked_groups)
    freeze('ntrs', nc, ns, dict(label_origin=LABEL_NASA + '; document found by NTRS title match (ntrs_match.py, score >= 0.5)',
                                use='training only'))
    pc, ps = peer()
    freeze('peer', pc, ps, dict(label_origin="another hackathon team's judgement from the report text (not NASA, not us)",
                                source='github.com/skyparado/APCTT-Hackathon-2026 (MIT), commit in build/phase25/peer_src/SOURCE_COMMIT.txt',
                                use='outside check only; never trained on'))


if __name__ == '__main__':
    main()
