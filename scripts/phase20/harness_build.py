"""Phase-20 harness: build and FREEZE a changing-conditions test set over every labelled real report, before any model run on it.

Pool (labels as recorded in their own frozen protocols; never edited here):
  public  99 organizer estimates (contracts/public-cases.json), requests from tools/get_public_cases.py --make-requests
  hard    21 natural reports (receipts/phase9/hard_protocol.json)      low 31 / holdout 30 (receipts/phase17)
  lowb    25 (receipts/phase18)        c 52 (receipts/phase19)         d  new batch D (receipts/phase20/batch_d_protocol.json, if frozen)
Conditions (expected outcome fixed by construction):
  orig          the report as is                                   -> its label
  distractor    + an unrelated pool report as a second PDF, placed first or last (<= 300 pages in total) -> the report's label
  wrong_far     an assessment target from an unrelated field (list below, disjoint from the phase-19 exam list) -> abstain, out of scope
  wrong_near    the target of another USGS pool report from a different topic (no shared content word) -> abstain, out of scope
Changed checklist IDs are a run option of harness_run.py on the same files (expected: identical TRL).
Run: python harness_build.py [--seed N] [--per-condition K]  -> build/phase20/harness_s<seed>/<case>.json, receipts/phase20/harness_s<seed>.json (+ .sha256)
"""
import argparse, copy, hashlib, json, random, re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
WRONG_FAR = [
    ('Sodium-ion grid battery electrolyte additive', 'stationary grid energy storage'),
    ('Robotic laparoscopic suturing instrument', 'hospital operating theatres'),
    ('Jet-engine turbine-blade thermal barrier coating', 'commercial aircraft engines'),
    ('Large-language-model customer-support chatbot', 'retail banking call centres'),
    ('Lab-grown meat bioreactor scaffold', 'food manufacturing plants'),
    ('Automotive lidar for driver-assistance systems', 'passenger cars on public roads'),
    ('Smart-contract payment settlement platform', 'interbank payments'),
    ('3D-printed titanium hip implant', 'orthopaedic surgery'),
    ('Superconducting qubit control electronics', 'quantum computing data centres'),
    ('Hydrogen fuel-cell bus drivetrain', 'urban public transport fleets'),
    ('Antibody-drug conjugate for breast cancer', 'oncology clinics'),
    ('Drone-based parcel delivery system', 'suburban last-mile logistics'),
]
WRONG_FAR_FRESH = [  # used by every seed except 20, so thresholds tuned on seed 20 are checked on targets they never saw
    ('Contact-lens glucose sensor', 'home diabetes self-monitoring'),
    ('Electric aircraft battery thermal-runaway barrier', 'regional electric aircraft'),
    ('Gene therapy viral vector purification column', 'biopharmaceutical manufacturing'),
    ('Augmented-reality headset waveguide display', 'consumer smart glasses'),
    ('Solid-oxide electrolyser stack seal', 'green hydrogen production plants'),
    ('Wireless electric-vehicle charging pad', 'public parking garages'),
    ('Neuromorphic vision chip for robots', 'industrial pick-and-place robots'),
    ('Plant-based egg substitute protein blend', 'industrial bakeries'),
    ('Satellite-to-phone direct radio link', 'rural mobile coverage'),
    ('Catheter-based heart-valve replacement', 'cardiology clinics'),
    ('Self-healing concrete bacterial additive', 'highway bridge decks'),
    ('Cloud gaming video-streaming codec', 'consumer game streaming services'),
]
STOP = set('the and for with from into over under of in on at to by a an or as its their using based model models data method methods '
           'analysis system systems approach technique techniques study united states usgs survey geological'.split())


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def pool():
    """[{key, source, name, request, label, acceptable, pages, target}] for every labelled report whose request file exists."""
    out = []
    for c in read(KIT / 'contracts/public-cases.json')['cases']:
        out.append(dict(source='public', name=c['case_id'], request=KIT / 'build/public_requests' / f"{c['case_id']}.json",
                        label=c['reference_labels']['estimated_trl'], acceptable=None, pages=c['page_count'], target=c['assessment_target']['description']))
    for h in read(KIT / 'receipts/phase9/hard_protocol.json')['natural']:
        out.append(dict(source='hard', name=h['name'], request=KIT / 'build/phase9/requests' / f"{h['name']}.json", label=h['reference_trl'],
                        acceptable=h.get('acceptable'), pages=h['page_count'], target=h['assessment_target']['description']))
    for src, proto, req in (('low', 'receipts/phase17/lowtrl_protocol.json', 'build/phase17/requests'),
                            ('holdout', 'receipts/phase17/holdout_protocol.json', 'build/phase17/requests_holdout'),
                            ('lowb', 'receipts/phase18/lowtrl_b_protocol.json', 'build/phase18/requests_b'),
                            ('c', 'receipts/phase19/batch_c_protocol.json', 'build/phase19/requests_c'),
                            ('d', 'receipts/phase20/batch_d_protocol.json', 'build/phase20/requests_d')):
        if not (KIT / proto).exists():
            continue
        for c in read(KIT / proto)['cases']:
            out.append(dict(source=src, name=c['name'], request=KIT / req / f"{c['name']}.json", label=c['reference_trl'],
                            acceptable=c.get('acceptable'), pages=c['page_count'], target=c['assessment_target']['description']))
    missing = [p for p in out if not p['request'].exists()]
    if missing:
        print(f'{len(missing)} pool reports have no request file and are left out, e.g.', [m['name'] for m in missing[:5]])
    return [dict(p, key=f"{p['source']}:{p['name']}") for p in out if p['request'].exists()]


def write(path, data):
    try:
        path.write_bytes(data if isinstance(data, bytes) else data.encode('utf-8'))
    except OSError as e:
        raise SystemExit(f'cannot write {path}: {e}')


def words(text):
    return {w for w in re.findall(r'[a-z]{4,}', text.lower()) if w not in STOP}


def band(t):
    return 'none' if t is None else 'trl1-3' if t <= 3 else 'trl4-5' if t <= 5 else 'trl6' if t == 6 else 'trl7-9'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=20)
    ap.add_argument('--per-condition', type=int, default=40, help='reports per perturbed condition, stratified over TRL bands')
    a = ap.parse_args()
    rng = random.Random(a.seed)
    P = pool()
    out_dir = KIT / f'build/phase20/harness_s{a.seed}'
    proto_path = KIT / f'receipts/phase20/harness_s{a.seed}.json'
    if proto_path.exists():
        raise SystemExit(f'{proto_path} is frozen already; use another --seed')
    try:
        out_dir.mkdir(parents=True, exist_ok=True); proto_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f'cannot create output folders: {e}')
    by_band = defaultdict(list)
    for p in P:
        by_band[band(p['label'])].append(p)

    def stratified(k):  # round-robin over bands so the rare bands (TRL 1-3, 7-9) are not crowded out by TRL 6
        bands = [rng.sample(v, len(v)) for b, v in sorted(by_band.items()) if b != 'none']
        picked = []
        while len(picked) < k and any(bands):
            for b in bands:
                if b and len(picked) < k:
                    picked.append(b.pop())
        return picked

    cases, hashes = [], {}

    def emit(name, kind, src, body, expected, acceptable, reasons, note):
        body['request_id'] = f'h20-{a.seed}-{name}'
        blob = json.dumps(body).encode()
        write(out_dir / f'{name}.json', blob)
        hashes[name] = hashlib.sha256(blob).hexdigest()
        cases.append(dict(name=name, kind=kind, source=src['key'], label=src['label'], band=band(expected), expected_trl=expected,
                          acceptable=acceptable, accepted_reasons=reasons, note=note))

    for p in P:
        emit(f"orig-{p['source']}-{p['name']}", 'orig', p, read(p['request']), p['label'], p['acceptable'],
             None if p['label'] is not None else ['insufficient evidence'], 'unchanged report')
    for i, p in enumerate(stratified(a.per_condition)):
        others = [q for q in P if band(q['label']) != band(p['label']) and q['pages'] + p['pages'] <= 300 and not (words(q['target']) & words(p['target']))]
        if not others:
            continue
        q = rng.choice(others); body = read(p['request']); extra = copy.deepcopy(read(q['request'])['case']['documents'][0])
        docs = body['case']['documents']
        if len(docs) >= 3:
            continue
        extra['document_id'] = f'D{len(docs) + 1}'
        first = i % 2 == 0
        body['case']['documents'] = [extra] + docs if first else docs + [extra]
        emit(f"distractor-{p['source']}-{p['name']}", 'distractor', p, body, p['label'], p['acceptable'], None,
             f"{q['key']} added {'first' if first else 'last'}")
    for i, p in enumerate(stratified(a.per_condition)):
        far = WRONG_FAR if a.seed == 20 else WRONG_FAR_FRESH
        tgt, env = far[i % len(far)]; body = read(p['request']); c = body['case']
        c['assessment_target'] = dict(c['assessment_target'], description=tgt); c['intended_environment'] = env; c['intended_application'] = f'Assess evidence for {tgt}'
        emit(f"wrongfar-{p['source']}-{p['name']}", 'wrong_far', p, body, None, [], ['out of scope'], f'target replaced by: {tgt}')
    for p in stratified(a.per_condition):
        others = [q for q in P if not (words(q['target']) & words(p['target'])) and q['source'] != 'public']
        if not others:
            continue
        q = rng.choice(others); qc = read(q['request'])['case']; body = read(p['request']); c = body['case']
        c['assessment_target'] = copy.deepcopy(qc['assessment_target']); c['intended_environment'] = qc.get('intended_environment', '')
        c['intended_application'] = qc.get('intended_application', '')
        emit(f"wrongnear-{p['source']}-{p['name']}", 'wrong_near', p, body, None, [], ['out of scope'], f"target of {q['key']}")
    proto = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), seed=a.seed, rule='Frozen before any model run on these files; the scorer reads only this file.',
                 label_origin='public: organizer estimates; others: team labels from abstracts (not expert labels); perturbed kinds: by construction',
                 n=len(cases), kinds={k: sum(c['kind'] == k for c in cases) for k in ('orig', 'distractor', 'wrong_far', 'wrong_near')},
                 bands={b: sum(c['band'] == b and c['kind'] == 'orig' for c in cases) for b in ('trl1-3', 'trl4-5', 'trl6', 'trl7-9', 'none')},
                 request_sha256=hashes, cases=cases)
    text = json.dumps(proto, indent=1)
    write(proto_path, text)
    write(proto_path.with_suffix('.sha256'), hashlib.sha256(text.encode()).hexdigest())
    print('frozen', proto_path, proto['kinds'], proto['bands'])


if __name__ == '__main__':
    main()
