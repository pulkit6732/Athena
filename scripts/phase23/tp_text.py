"""Phase 23: dump the engine's summary region (the text its LLM probes read) for every case of a protocol, as JSON {name: text}.

Run (pinned base): python tp_text.py PKG_DIR PROTOCOL.json REQUESTS_DIR OUT.json [--kind orig]
"""
import argparse, base64, json, sys
from pathlib import Path


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pkg', type=Path); ap.add_argument('protocol'); ap.add_argument('requests', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--kind')
    a = ap.parse_args()
    sys.path.insert(0, str(a.pkg.resolve()))
    import pypdfium2 as pdfium
    from participant_module import evidence_v3 as ev
    from participant_module.llm_probe import summary_region
    out, failed = {}, []
    for c in read(a.protocol)['cases']:
        if a.kind and c.get('kind') != a.kind:
            continue
        try:
            case = read(a.requests / f"{c['name']}.json")['case']
            raw = []
            for d in case['documents']:
                doc = pdfium.PdfDocument(base64.b64decode(d['content_base64'], validate=True))
                raw += [doc[i].get_textpage().get_text_range() for i in range(len(doc))]
                doc.close()
            out[c['name']] = summary_region(raw, [ev.page_class(t, i + 1, len(raw)) for i, t in enumerate(raw)])
        except Exception as e:  # unreadable request or PDF: recorded
            failed.append((c['name'], f'{type(e).__name__}'))
    try:
        a.out.write_text(json.dumps(out), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write {a.out}: {e}')
    print('wrote', a.out, len(out), 'texts; failed', failed)


if __name__ == '__main__':
    main()
