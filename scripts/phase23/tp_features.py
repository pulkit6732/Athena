"""Phase 23: Qwen3-1.7B hidden states for every case of a protocol (same prompt and summary region as the engine's layer head).

Generalises scripts/phase20/layer_features.py: any protocol (cases[].name + reference_trl or expected_trl), optional kind filter,
resumable per case. Stores per case the mean-pooled and last-token state of every layer (float16) and the digit 1-9 log-probs
for the nine-option stage question (the same STAGE9_QUESTION as phase 20).
Run (pinned base, GPU): python tp_features.py PKG_DIR PROTOCOL.json REQUESTS_DIR OUT.npz [--kind orig]
"""
import argparse, base64, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase20'))
from layer_features import STAGE9_QUESTION  # noqa: E402  (identical wording keeps features comparable)


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


def pages_of(case):
    import pypdfium2 as pdfium
    out = []
    for d in case['documents']:
        doc = pdfium.PdfDocument(base64.b64decode(d['content_base64'], validate=True))
        out += [doc[i].get_textpage().get_text_range() for i in range(len(doc))]
        doc.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pkg', type=Path); ap.add_argument('protocol'); ap.add_argument('requests', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--kind')
    ap.add_argument('--model', default='qwen3-1.7b', help='LLMProbe catalogue id, e.g. qwen3-4b-instruct-2507-nf4')
    a = ap.parse_args()
    sys.path.insert(0, str(a.pkg.resolve()))
    import torch
    from participant_module import evidence_v3 as ev
    from participant_module.llm_probe import LLMProbe, build_prompt, summary_region
    cases = [c for c in read(a.protocol)['cases'] if a.kind is None or c.get('kind') == a.kind]
    probe = LLMProbe(a.model)
    digits = [probe.tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(1, 10)]
    names, labels, last, mean, mc9, failed = [], [], [], [], [], []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for c in cases:
            f = a.requests / f"{c['name']}.json"
            if not f.exists():
                failed.append((c['name'], 'no request file')); continue
            try:
                case = read(f)['case']
                raw = pages_of(case)
                region = summary_region(raw, [ev.page_class(t, i + 1, len(raw)) for i, t in enumerate(raw)])
                ids = probe.tokenizer(build_prompt(probe.tokenizer, case, region, STAGE9_QUESTION), return_tensors='pt').to(probe.device)
                o = probe.model(**ids, output_hidden_states=True)
            except Exception as e:  # unreadable PDF or CUDA error: recorded, the case is left out of the file
                failed.append((c['name'], f'{type(e).__name__}: {str(e)[:120]}'))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            hs = torch.stack(o.hidden_states)[:, 0].float()
            last.append(hs[:, -1].cpu().numpy().astype(np.float16)); mean.append(hs.mean(1).cpu().numpy().astype(np.float16))
            mc9.append(torch.log_softmax(o.logits[0, -1].float()[digits], -1).cpu().numpy())
            names.append(c['name']); labels.append(c.get('reference_trl', c.get('expected_trl')) or -1)
            if len(names) % 25 == 0:
                print(len(names), 'of', len(cases), round(time.perf_counter() - t0), 's', flush=True)
    probe.close()
    try:
        np.savez_compressed(a.out, names=np.array(names), labels=np.array(labels), last=np.stack(last), mean=np.stack(mean),
                            mc9=np.stack(mc9), model=np.array(a.model))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot write {a.out}: {e}')
    print('wrote', a.out, len(names), 'cases; failed', failed, flush=True)


if __name__ == '__main__':
    main()
