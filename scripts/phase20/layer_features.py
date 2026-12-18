"""L4a: read Qwen3-1.7B layer by layer on each labelled report (no weight change) and keep every layer's hidden state.

For each 'orig' case of a frozen harness protocol: page text (pypdfium2, as phase 18), the engine's own summary region and prompt
builder (participant_module.llm_probe) with the nine-option stage question, one forward pass with output_hidden_states, then per
layer (embeddings + 28 blocks) the last-token state and the mean over the prompt tokens (float16), plus the digit 1-9 log-probs.
Run (pinned base, GPU): python layer_features.py PKG_DIR PROTOCOL.json REQUESTS_DIR OUT.npz
"""
import base64, json, sys, time
from pathlib import Path

import numpy as np

STAGE9_QUESTION = (  # same wording as scripts/phase18/stage_features.py
    'Which best describes the most advanced stage that the assessed technology itself reached in this report? '
    '1) only basic scientific principles, observations or literature are described; '
    '2) a concept, design or intended application is formulated, without results for the technology itself; '
    '3) analytical calculations, desktop analysis or laboratory or synthetic-data results show that the idea works (proof of concept); '
    '4) an early version was tested in a laboratory or controlled setting against reference data; '
    '5) an early version was tested or calibrated in a simulated or relevant setting representative of the intended use, with results; '
    '6) a representative version was applied and evaluated in a real study area or relevant environment, with results; '
    '7) a near-final version was demonstrated in the actual operational environment by its users; '
    '8) the final version was completed and qualified against its requirements; '
    '9) the final version is used successfully in actual operations, or delivered as an operational product or service, over a stated period. '
    'Answer with a single digit from 1 to 9.')


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def pages_of(case):
    import pypdfium2 as pdfium
    out = []
    for d in case['documents']:
        try:
            doc = pdfium.PdfDocument(base64.b64decode(d['content_base64'], validate=True))
        except Exception as e:  # bad base64 (binascii.Error) or pypdfium2's own PdfiumError for unreadable files
            raise SystemExit(f"cannot open a PDF of {case['case_id']}: {e}")
        out += [doc[i].get_textpage().get_text_range() for i in range(len(doc))]
    return out


def main():
    if len(sys.argv) != 5:
        raise SystemExit('usage: layer_features.py PKG_DIR PROTOCOL.json REQUESTS_DIR OUT.npz')
    pkg, proto, req, out = (Path(a) for a in sys.argv[1:])
    sys.path.insert(0, str(pkg.resolve()))
    import torch
    from participant_module import evidence_v3 as ev
    from participant_module.llm_probe import LLMProbe, build_prompt, summary_region
    cases = [c for c in read(proto)['cases'] if c['kind'] == 'orig']
    probe = LLMProbe('qwen3-1.7b')
    digits = [probe.tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(1, 10)]
    names, labels, sources, last, mean, mc9 = [], [], [], [], [], []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for c in cases:
            case = read(Path(req) / f"{c['name']}.json")['case']
            raw = pages_of(case)
            region = summary_region(raw, [ev.page_class(t, i + 1, len(raw)) for i, t in enumerate(raw)])
            ids = probe.tokenizer(build_prompt(probe.tokenizer, case, region, STAGE9_QUESTION), return_tensors='pt').to(probe.device)
            o = probe.model(**ids, output_hidden_states=True)
            hs = torch.stack(o.hidden_states)[:, 0].float()  # [layers + 1, tokens, hidden]
            last.append(hs[:, -1].cpu().numpy().astype(np.float16)); mean.append(hs.mean(1).cpu().numpy().astype(np.float16))
            mc9.append(torch.log_softmax(o.logits[0, -1].float()[digits], -1).cpu().numpy())
            names.append(c['name']); labels.append(-1 if c['expected_trl'] is None else c['expected_trl']); sources.append(c['source'])
            print(len(names), c['name'], c['expected_trl'], int(np.argmax(mc9[-1])) + 1, round(time.perf_counter() - t0), flush=True)
    probe.close()
    try:
        np.savez_compressed(out, names=np.array(names), labels=np.array(labels), sources=np.array(sources), last=np.stack(last),
                            mean=np.stack(mean), mc9=np.stack(mc9))
    except OSError as e:
        raise SystemExit(f'cannot write {out}: {e}')
    print('wrote', out, len(names), 'reports')


if __name__ == '__main__':
    main()
