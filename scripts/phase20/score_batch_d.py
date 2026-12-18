"""Paired score of two packages on batch D (frozen, unseen): kit A per report, per-band summary, and the reports where they differ.

Run (pinned base): python score_batch_d.py RUN_DIR_A RUN_DIR_B [--tag TAG]   (protocol: receipts/phase20/batch_d_protocol.json + .sha256)
"""
import argparse, hashlib, json, sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KIT / 'scripts/phase19'))
import metric as M  # noqa: E402

PROTO = KIT / 'receipts/phase20/batch_d_protocol.json'


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('a', type=Path); ap.add_argument('b', type=Path); ap.add_argument('--tag')
    ap.add_argument('--batch', default='d', choices=('d', 'e'), help='which frozen batch protocol to score against')
    args = ap.parse_args()
    global PROTO
    PROTO = KIT / f'receipts/phase20/batch_{args.batch}_protocol.json'
    try:
        text = PROTO.read_text(encoding='utf-8'); frozen = PROTO.with_suffix('.sha256').read_text(encoding='utf-8').strip()
    except OSError as e:
        raise SystemExit(f'cannot read the batch-D protocol: {e}')
    if hashlib.sha256(text.encode()).hexdigest() != frozen:
        raise SystemExit('batch-D protocol does not match its frozen hash')
    cases = json.loads(text)['cases']
    out, recs = {}, {args.a.name: [], args.b.name: []}
    for c in cases:
        row = dict(label=c['reference_trl'])
        for run in (args.a, args.b):
            f = run / f"{c['name']}.json"
            r = (read(f).get('row') if f.exists() else None) or dict(status='missing')
            pred = r.get('predicted_trl') if r['status'] == 'completed' else None
            a = 0. if r['status'] in ('failed', 'missing') else M.a_score(pred, c['reference_trl'])
            row[run.name] = dict(status=r['status'], pred=pred, reason=r.get('reason'), a=a, seconds=r.get('seconds'))
            if r['status'] not in ('failed', 'missing'):
                recs[run.name].append(dict(pred=pred, label=c['reference_trl'], group=c['name']))
        out[c['name']] = row
    summary = {k: {m: v[m] for m in ('n', 'a_mean', 'a_band_balanced', 'per_band')} for k, v in ((k, M.evaluate(r, draws=500)) for k, r in recs.items())}
    for name, row in out.items():
        x, y = row[args.a.name], row[args.b.name]
        flag = '' if x['pred'] == y['pred'] else '  <- differs'
        print(f"{name:14s} label {row['label']}  {args.a.name}: {x['pred'] or x['status']} ({x['a']})  {args.b.name}: {y['pred'] or y['status']} ({y['a']}){flag}")
    for k, v in summary.items():
        print(k, v)
    if args.tag:
        dest = KIT / f'receipts/phase20/batch_{args.batch}_score_{args.tag}.json'
        try:
            dest.write_text(json.dumps(dict(protocol_sha256=frozen, summary=summary, cases=out), indent=1), encoding='utf-8')
        except OSError as e:
            raise SystemExit(f'cannot write {dest}: {e}')
        print('wrote', dest)


if __name__ == '__main__':
    main()
