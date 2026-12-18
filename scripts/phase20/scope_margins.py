"""L7 margins: for candidate thresholds on domain_top5 alone, how many real reports would wrongly abstain and how many wrong targets
are caught (harness run), plus the not-determinable real reports. Also prints per-band OOF results of chosen L6 variants.
Run: python scope_margins.py PROTOCOL.json RUN_DIR FIT_LAYERS.json
"""
import json, sys
from pathlib import Path


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def main():
    if len(sys.argv) != 4:
        raise SystemExit('usage: scope_margins.py PROTOCOL.json RUN_DIR FIT_LAYERS.json')
    proto, run, fit = read(sys.argv[1]), Path(sys.argv[2]), read(sys.argv[3])
    groups = {}
    for c in proto['cases']:
        f = run / f"{c['name']}.json"
        top5 = (((read(f).get('diag') or {}).get('scope') or {}).get('domain_top5')) if f.exists() else None
        if top5 is None:
            continue
        g = c['kind'] if c['kind'].startswith('wrong') else 'real_nd' if c['expected_trl'] is None else 'real'
        groups.setdefault(g, []).append((top5, c['name']))
    for g, v in groups.items():
        v.sort(); print(g, len(v), 'lowest:', [(round(t, 3), n) for t, n in v[:3]])
    for t in (.40, .45, .48, .50, .52):
        print(f'top5 < {t:.2f}:', {g: sum(x < t for x, _ in v) for g, v in groups.items()})
    for k in ('groupkfold/engine/override>0.6/max5', 'groupkfold/engine+layer/override>0.5/max5', 'groupkfold/engine+layer/override>0.6/max5',
              'leave_source_out/engine/override>0.6/max5', 'leave_source_out/engine+layer/override>0.5/max5'):
        print(k, fit['L6'][k]['per_band'])


if __name__ == '__main__':
    main()
