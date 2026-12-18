"""Phase 21 C experiment: list every met criterion whose FIRST quote differs between two runs on the same cases (for human
adjudication before/after), plus criterion coverage and TRL changes. Batch membership decides development (F) vs held-out (E).
Run: python quote_diff.py BASE_DIR NEW_DIR BATCH_F_PROTOCOL.json BATCH_E_PROTOCOL.json
"""
import json, sys
from pathlib import Path


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def main():
    if len(sys.argv) != 5:
        raise SystemExit('usage: quote_diff.py BASE_DIR NEW_DIR BATCH_F_PROTOCOL.json BATCH_E_PROTOCOL.json')
    base, new = Path(sys.argv[1]), Path(sys.argv[2])
    split = {c['name']: 'dev-F' for c in read(sys.argv[3])['cases']} | {c['name']: 'heldout-E' for c in read(sys.argv[4])['cases']}
    stats = {s: dict(cases=0, met_base=0, met_new=0, first_quote_changed=0, trl_changed=0) for s in ('dev-F', 'heldout-E')}
    for f in sorted(new.glob('*.json')):
        n = f.stem; s = split.get(n)
        if s is None or not (base / f.name).exists():
            continue
        rb, rn = read(base / f.name).get('result') or {}, read(f).get('result') or {}
        st = stats[s]; st['cases'] += 1; st['trl_changed'] += rb.get('predicted_trl') != rn.get('predicted_trl')
        for cid, status in (rn.get('criterion_status') or {}).items():
            st['met_new'] += status == 'met'; st['met_base'] += (rb.get('criterion_status') or {}).get(cid) == 'met'
            eb, en = (rb.get('evidence_reference') or {}).get(cid) or [], (rn.get('evidence_reference') or {}).get(cid) or []
            if status == 'met' and eb and en and (eb[0]['page'], eb[0]['supporting_span']) != (en[0]['page'], en[0]['supporting_span']):
                st['first_quote_changed'] += 1
                print(f"[{s}] {n} {cid} (TRL {rn.get('predicted_trl')})\n   OLD p{eb[0]['page']}: {' '.join(eb[0]['supporting_span'].split())[:230]}\n"
                      f"   NEW p{en[0]['page']}: {' '.join(en[0]['supporting_span'].split())[:230]}")
    for s, st in stats.items():
        print(s, st)


if __name__ == '__main__':
    main()
