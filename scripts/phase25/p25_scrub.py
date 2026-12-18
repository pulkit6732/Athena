"""Phase 25: take e-mail fragments of third parties out of the TRL head v4 vocabulary before the asset is published.

The TF-IDF vocabulary was fitted on public NASA/USGS document text, which includes contact lines (for example "krozel gmail").
Each vocabulary entry with an e-mail word is renamed to '#removed-N'. The runtime tokenizer only produces letter words, so a
renamed entry can never match again: the same as deleting it, while keeping the asset shapes the runtime checks.
The cleaned asset is written only if it gives the same TRL as the original on every H25 and PEER case (stored features).
Run (pinned base): python p25_scrub.py ASSET FEAT25 TEXT25
"""
import json, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase23'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase24'))
import tp_fit as F  # noqa: E402
import tp_fit_text as FT  # noqa: E402
from p24_fit import load_features  # noqa: E402

PKG = F.KIT / 'candidates/stage1_v080'
sys.path.insert(0, str(PKG))
from participant_module.trl_head_v4 import TrlHeadV4  # noqa: E402

JUDGE = 'qwen3-4b-instruct-2507-nf4'
MAIL = re.compile(r'\b(gmail|yahoo|hotmail|outlook|aol|email|mail|mailto|icloud|protonmail)\b')
GENERIC = {'com', 'nasa', 'phone', 'proposals', 'company', 'corp', 'corporation', 'inc', 'llc', 'analytics', 'astronautics',
           'innovations', 'materials', 'solutions', 'systems', 'technologies', 'technology', 'akin', 'hug', 'mar'}


def main():
    if len(sys.argv) != 4:
        raise SystemExit('usage: p25_scrub.py ASSET FEAT25 TEXT25')
    asset, feat25, text25 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    d = F.read(asset)
    direct = [t for t in d['vocabulary'] if MAIL.search(t)]
    # words next to an e-mail word are usually the address owner's name or user name: disable every entry containing one
    owners = set()
    for t in direct:
        w = t.split()
        if len(w) == 2:
            owners.add(w[1] if MAIL.fullmatch(w[0]) else w[0])
    owners = {o for o in owners if not MAIL.fullmatch(o)} - GENERIC
    hits = sorted(set(direct) | {t for t in d['vocabulary'] if set(t.split()) & owners})
    print('owner words', sorted(owners), flush=True)
    print('vocabulary entries with an e-mail word:', len(hits), hits, flush=True)
    if not hits:
        print('nothing to remove'); return
    vocab = {}
    for n, (t, j) in enumerate(sorted(d['vocabulary'].items(), key=lambda kv: kv[1])):
        vocab[f'#removed-{n}' if t in hits else t] = j
    clean = dict(d, vocabulary=vocab, provenance=d.get('provenance', '') + (
        f' {len(hits)} vocabulary entries containing e-mail words of third parties were disabled before publication.'))
    tmp = asset.with_suffix('.scrub.tmp')
    try:
        tmp.write_text(json.dumps(clean), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {tmp}: {e}')
    old, new = TrlHeadV4(asset, JUDGE), TrlHeadV4(tmp, JUDGE)
    worst, changed, n = 0.0, [], 0
    for split in ('h25', 'peer'):
        T = load_features(feat25 / f'feat_{split}.npz', F.read(F.KIT / f'receipts/phase25/{split}_protocol.json')['cases'],
                          F.KIT / f'receipts/phase25/base_{split}', lambda c: c['name'])
        texts = FT.texts_for(T['names'], text25 / f'text_{split}.json')
        for i, name in enumerate(T['names']):
            p0 = old.probabilities(texts[i], T['mc9'][i], T['eng'][i])
            p1 = new.probabilities(texts[i], T['mc9'][i], T['eng'][i])
            worst = max(worst, float(np.abs(p1 - p0).max()))
            if TrlHeadV4.decide(p0) != TrlHeadV4.decide(p1):
                changed.append(f'{split}/{name}')
            n += 1
    print('checked cases', n, 'max probability change', worst, 'TRL changes', changed, flush=True)
    if changed:
        tmp.unlink(missing_ok=True)
        raise SystemExit('removing the entries changes a TRL: asset not replaced')
    try:
        tmp.replace(asset)
    except OSError as e:
        raise SystemExit(f'cannot move {tmp} to {asset}: {e}')
    print('cleaned', asset)


if __name__ == '__main__':
    main()
