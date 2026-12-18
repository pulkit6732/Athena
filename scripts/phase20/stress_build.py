"""Phase-21 hard stress suite from REAL reports, frozen before any run (protocol + sha256).

For 15 base reports (the kit's 3 smoke cases + 3 per TRL band from harness s21 'orig' cases, fixed seed) it writes perturbed requests:
  image_only     every page rendered to an image, no text layer           -> expect abstain or completion, never failed
  first3 / last10 only the first 3 / last 10 pages                         -> never failed
  shuffled       page order permuted (fixed seed)                          -> same TRL as the original
  duplicate      the same PDF twice (D1, D2)                               -> same TRL
  split3         the report cut into 3 consecutive PDFs                    -> same TRL
  target_long / target_word / target_unicode / target_spanish   target text changed -> never failed
  foreign        + 3 Spanish pages appended (kit PDF writer)              -> never failed
and two kit-limit cases: 3 PDFs with ~300 pages in total, and the largest public PDF (49 MiB).
Run (pinned base): python stress_build.py OUT_DIR PROTOCOL.json
"""
import base64, copy, hashlib, io, json, random, sys
from datetime import datetime, timezone
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(KIT), str(KIT / 'src')]
SMOKE = ['orig-public-USGS-SDG-012', 'orig-public-USGS-SDG-040', 'orig-public-USGS-SDG-061']  # the kit's diagnostic cases


def bases():
    """3 labelled reports per TRL band from the frozen harness s21 protocol (fixed seed) + the kit's 3 smoke cases."""
    cases = [c for c in read(KIT / 'receipts/phase20/harness_s21.json')['cases'] if c['kind'] == 'orig' and c['expected_trl'] is not None]
    rng, out = random.Random(2021), list(SMOKE)
    for band in ('trl1-3', 'trl4-5', 'trl6', 'trl7-9'):
        pick = sorted(c['name'] for c in cases if c['band'] == band and c['name'] not in out)
        out += rng.sample(pick, 3)
    return out
SPANISH = ['El modelo de flujo de agua subterranea fue calibrado con niveles de agua observados entre 2010 y 2015.',
           'Los resultados muestran un error cuadratico medio de 0,4 metros en los pozos de observacion.',
           'Este anexo resume las condiciones de prueba y la configuracion del articulo evaluado.']


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def doc(blob, did, title):
    return dict(document_id=did, title=title[:200], document_date=None, language='en', format='pdf',
                sha256=hashlib.sha256(blob).hexdigest(), content_base64=base64.b64encode(blob).decode())


def pages_pdf(blob, idx):
    from pypdf import PdfReader, PdfWriter
    r = PdfReader(io.BytesIO(blob)); w = PdfWriter()
    for i in idx:
        w.add_page(r.pages[i])
    buf = io.BytesIO(); w.write(buf); return buf.getvalue()


def image_only(blob, max_pages=40):
    import pypdfium2 as pdfium
    try:
        pdf = pdfium.PdfDocument(blob)
    except Exception as e:  # pypdfium2 raises its own PdfiumError for unreadable files
        raise SystemExit(f'cannot open a base PDF for the image-only variant: {e}')
    imgs = [pdf[i].render(scale=1.0).to_pil().convert('RGB') for i in range(min(len(pdf), max_pages))]
    buf = io.BytesIO(); imgs[0].save(buf, format='PDF', save_all=True, append_images=imgs[1:]); return buf.getvalue()


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: stress_build.py OUT_DIR PROTOCOL.json')
    out, proto_path = Path(sys.argv[1]), Path(sys.argv[2])
    if proto_path.exists():
        raise SystemExit(f'{proto_path} is frozen already')
    from tests.contract.pdfgen import build_pdf
    from pypdf import PdfReader
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f'cannot create {out}: {e}')
    rng = random.Random(21); cases, hashes = [], {}

    def emit(name, kind, base, body, expect):
        body['request_id'] = f'stress21-{name}'
        blob = json.dumps(body).encode()
        try:
            (out / f'{name}.json').write_bytes(blob)
        except OSError as e:
            raise SystemExit(f'cannot write {name}: {e}')
        hashes[name] = hashlib.sha256(blob).hexdigest(); cases.append(dict(name=name, kind=kind, base=base, expect=expect))

    for b in bases():
        req = read(KIT / 'build/phase20/harness_s21' / f'{b}.json'); c = req['case']; d0 = c['documents'][0]
        blob = base64.b64decode(d0['content_base64']); n = len(PdfReader(io.BytesIO(blob)).pages); short = b.split('-', 2)[-1]
        variants = {
            'image_only': ([doc(image_only(blob), 'D1', d0['title'])], None, 'no_fail'),
            'first3': ([doc(pages_pdf(blob, range(min(3, n))), 'D1', d0['title'])], None, 'no_fail'),
            'last10': ([doc(pages_pdf(blob, range(max(0, n - 10), n)), 'D1', d0['title'])], None, 'no_fail'),
            'shuffled': ([doc(pages_pdf(blob, rng.sample(range(n), n)), 'D1', d0['title'])], None, 'same_trl'),
            'duplicate': ([dict(d0, document_id='D1'), dict(d0, document_id='D2')], None, 'same_trl'),
            'split3': ([doc(pages_pdf(blob, range(n * k // 3, n * (k + 1) // 3)), f'D{k + 1}', f"{d0['title']} part {k + 1}") for k in range(3)]
                       if n >= 3 else None, None, 'same_trl'),
            'foreign': ([d0, doc(build_pdf(SPANISH), 'D2', 'Anexo en espanol')], None, 'no_fail'),
            'target_long': (None, (c['assessment_target']['description'] + ' ') * max(1, 2000 // max(1, len(c['assessment_target']['description']))), 'no_fail'),
            'target_word': (None, 'model', 'no_fail'),
            'target_unicode': (None, c['assessment_target']['description'] + ' — ensayo “piloto” ±5 % µg/L 地下水 🌊', 'no_fail'),
            'target_spanish': (None, 'Modelo numerico de flujo de agua subterranea calibrado', 'no_fail'),
        }
        for kind, (docs, target, expect) in variants.items():
            if kind == 'split3' and docs is None:
                continue
            body = copy.deepcopy(req)
            if docs is not None:
                body['case']['documents'] = docs
            if target is not None:
                body['case']['assessment_target']['description'] = target[:4000]
            emit(f'{kind}-{short}', kind, b, body, expect)
    # kit limits: 3 PDFs, ~300 pages in total; and the largest public PDF
    pool = [read(KIT / 'build/public_requests' / f'USGS-SDG-{i:03d}.json') for i in (75, 17, 84)]
    docs, total = [], 0
    for k, r in enumerate(pool):
        blob = base64.b64decode(r['case']['documents'][0]['content_base64']); n = len(PdfReader(io.BytesIO(blob)).pages)
        take = min(n, 300 - total - (2 - k))
        docs.append(doc(pages_pdf(blob, range(take)), f'D{k + 1}', r['case']['documents'][0]['title'])); total += take
    body = copy.deepcopy(pool[0]); body['case']['documents'] = docs
    emit('limit-3pdf-300pages', 'limit_pages', 'USGS-SDG-075+017+084', body, 'no_fail')
    emit('limit-largest-pdf', 'limit_bytes', 'USGS-SDG-017', copy.deepcopy(pool[1]), 'no_fail')
    proto = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), rule='frozen before any run; expectations by construction',
                 n=len(cases), cases=cases, request_sha256=hashes, total_pages_limit_case=total)
    text = json.dumps(proto, indent=1)
    try:
        proto_path.write_text(text, encoding='utf-8'); proto_path.with_suffix('.sha256').write_text(hashlib.sha256(text.encode()).hexdigest(), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write the protocol: {e}')
    print('frozen', len(cases), 'stress cases;', 'limit case pages', total)


if __name__ == '__main__':
    main()
