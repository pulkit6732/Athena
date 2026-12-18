"""Score a phase-20 harness run. Reads only the frozen protocol (checked against its .sha256) and harness_run.py outputs.

Run: python harness_score.py PROTOCOL.json RUN_DIR [--compare-ids IDS_RUN_DIR] [--tag TAG]
Per kind x TRL band: n, A (kit table, same rule as the phase-19 exam scorer), failed, abstained, false 'met' claims on cases where nothing
should be claimed; band-balanced and public-mix A (scripts/phase19/metric.py, group bootstrap CI) on the labelled 'orig' cases, per source too.
--compare-ids: share of cases whose TRL, status and every criterion status are identical under renamed checklist IDs.
"""
import argparse, hashlib, json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'phase19')]
import metric as M  # noqa: E402
from score_exam import score_case  # noqa: E402  (one A rule for exam and harness)

NOTHING_TO_CLAIM = ('wrong_far', 'wrong_near')


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('protocol', type=Path); ap.add_argument('run', type=Path)
    ap.add_argument('--compare-ids', type=Path); ap.add_argument('--tag', default=None)
    ap.add_argument('--anchors', type=Path, help='build/phase7_cache/silver_anchors.json: B proxy on public reports (phase 17 rule)')
    a = ap.parse_args()
    try:
        text = a.protocol.read_text(encoding='utf-8'); frozen = a.protocol.with_suffix('.sha256').read_text(encoding='utf-8').strip()
    except OSError as e:
        raise SystemExit(f'cannot read the protocol or its hash: {e}')
    if hashlib.sha256(text.encode()).hexdigest() != frozen:
        raise SystemExit('protocol does not match its frozen hash')
    proto = json.loads(text)
    rows = []
    for c in proto['cases']:
        f = a.run / f"{c['name']}.json"
        out = read(f) if f.exists() else None
        res = (out or {}).get('result')
        met = sorted(k for k, v in ((res or {}).get('criterion_status') or {}).items() if v == 'met')
        rows.append(dict(c, status=(res or {}).get('assessment_status', 'missing' if out is None else 'failed'), predicted=(res or {}).get('predicted_trl'),
                         reason=(res or {}).get('abstention_reason'), a=score_case(c, res), met=met, seconds=((out or {}).get('row') or {}).get('seconds'),
                         issues=((out or {}).get('row') or {}).get('issues'), net=((out or {}).get('row') or {}).get('network_attempts')))
    groups = defaultdict(list)
    for r in rows:
        groups[f"{r['kind']}/all"].append(r); groups[f"{r['kind']}/{r['band']}"].append(r)
        if r['kind'] == 'orig':
            groups[f"orig/source:{r['source'].split(':')[0]}"].append(r)
    table = {}
    for g, rs in sorted(groups.items()):
        t = dict(n=len(rs), a=round(sum(r['a'] for r in rs) / len(rs), 3), failed=sum(r['status'] in ('failed', 'missing') for r in rs),
                 abstained=sum(r['status'] == 'abstained' for r in rs))
        if rs[0]['kind'] in NOTHING_TO_CLAIM:
            t.update(cases_with_false_claims=sum(bool(r['met']) for r in rs), false_claims=sum(len(r['met']) for r in rs))
        table[g] = t
    lab = [dict(pred=None if r['status'] == 'abstained' else r['predicted'], label=r['expected_trl'], group=r['source'])
           for r in rows if r['kind'] == 'orig' and r['expected_trl'] is not None and r['status'] not in ('failed', 'missing')]
    strict = M.evaluate(lab) if lab else None
    stab = None
    if a.compare_ids:
        same = tot = 0
        for r in rows:
            f = a.compare_ids / f"{r['name']}.json"
            if r['kind'] != 'orig' or not f.exists():
                continue
            o, b = read(a.run / f"{r['name']}.json").get('result') or {}, read(f).get('result') or {}
            tot += 1
            same += all(o.get(k) == b.get(k) for k in ('assessment_status', 'predicted_trl', 'criterion_status'))
        stab = dict(compared=tot, identical=same)
    silver = None
    if a.anchors:  # met on the organizer-TRL criterion with an anchor page among the first 3 cited pages (silver, not gold)
        anchors, hits, n = read(a.anchors), 0, 0
        for r in rows:
            an = (anchors.get(r['source'].split(':', 1)[1]) or {}) if r['kind'] == 'orig' and r['source'].startswith('public:') else {}
            if not an.get('anchors'):
                continue
            res = (read(a.run / f"{r['name']}.json") if (a.run / f"{r['name']}.json").exists() else {}).get('result') or {}
            k = f"APCTT-C{an['trl']:02d}"; ev = (res.get('evidence_reference') or {}).get(k) or []
            n += 1; hits += res.get('criterion_status', {}).get(k) == 'met' and bool({e['page'] for e in ev[:3]} & set(an['anchors']))
        silver = dict(hits=hits, n=n, recall_at3=round(hits / max(1, n), 3))
    secs = [r['seconds'] for r in rows if r['seconds']]
    summary = dict(protocol=str(a.protocol), protocol_sha256=hashlib.sha256(text.encode()).hexdigest(), run=str(a.run), table=table,
                   strict_orig=strict, changed_ids=stab, silver_b_proxy=silver, seconds=dict(median=st.median(secs), max=max(secs)) if secs else None,
                   output_issues=sum(r['issues'] or 0 for r in rows), network_attempts=sum(r['net'] or 0 for r in rows), rows=rows)
    for g, t in table.items():
        print(f'  {g:28s} {t}')
    if strict:
        print('  strict (orig, labelled):', {k: strict[k] for k in ('n', 'a_mean', 'a_band_balanced', 'a_public_mix', 'ci95', 'per_band')})
    print('  silver B proxy (public, recall@3):', silver, '| changed ids:', stab, '| seconds', summary['seconds'], '| output issues', summary['output_issues'], '| network', summary['network_attempts'])
    if a.tag:
        dest = a.protocol.parent / f'score_{a.protocol.stem}_{a.tag}.json'
        try:
            dest.write_text(json.dumps(summary, indent=1), encoding='utf-8')
        except OSError as e:
            raise SystemExit(f'cannot write {dest}: {e}')
        print('wrote', dest)


if __name__ == '__main__':
    main()
