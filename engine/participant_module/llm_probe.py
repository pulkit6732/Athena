"""Catalogue-LLM readiness probes (deterministic yes/no log-odds, no free generation).

The LLM reads the report's own summary region (abstract/summary/conclusions on body pages,
plus the opening body pages) and answers fixed readiness questions. The answer is the
log-odds of the next token " Yes" vs " No"; nothing is generated, so outputs are
deterministic and cannot fabricate evidence. Answers are features for the readiness
classifier only; citations always come from verbatim page text, never from the LLM.
"""
from __future__ import annotations
import math
import os
import re
from pathlib import Path

QUESTIONS = (
    ('operational_delivery', 'Is the resulting product (for example maps, a model, equations, a tool or a data service) delivered for operational or public use, such as being published on a website or web application, linked to real-time data or forecasts, or used by an agency in its operations?'),
    ('field_validated', 'Was the model, method or product calibrated or validated against observed field measurements, with results reported as acceptable or satisfactory?'),
    ('limited_validation', 'Does the report state that calibration or validation was only partly successful, limited, unsatisfactory at many sites, inadequate, or only an exploratory or pilot study?'),
    ('field_system', 'Was a monitoring, sensor or survey system physically deployed and operated in the field, collecting data during an actual event or over repeated field campaigns?'),
    ('software_release', 'Is the technology a released, versioned software package or tool with installation or user instructions?'),
    ('example_only', 'Is the technology demonstrated only with example, test or synthetic data, without being applied to and evaluated against real observations?'),
    ('actual_event_operation', 'Was the system used successfully during an actual hurricane, flood or other emergency, with the collected data delivered or published?'),
)
QUESTION_NAMES = tuple(q for q, _ in QUESTIONS)

CATALOG = {
    'qwen3-1.7b': ('Qwen/Qwen3-1.7B', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e', False),
    'qwen3-4b-instruct-2507-nf4': ('Qwen/Qwen3-4B-Instruct-2507', 'cdbee75f17c01a7cc42f958dc650907174af0554', True),
}


def summary_region(pages: list[str], page_classes: list[str], max_chars: int = 7000) -> str:
    """Abstract/summary/conclusion pages first, then opening body pages, body pages only."""
    body = [(i, t) for i, (t, c) in enumerate(zip(pages, page_classes)) if c == 'body']
    picked = []
    for i, t in body:
        if re.search(r'(?im)^\s*(?:abstract|summary|conclusions?|summary and conclusions)\s*$', t):
            picked.append(i)
    for i, _ in body[:3]:
        if i not in picked:
            picked.append(i)
    text = []
    for i in sorted(set(picked)):
        text.append(re.sub(r'\s+', ' ', pages[i]).strip())
    joined = ' '.join(text)
    return joined[:max_chars]


def build_prompt(tokenizer, case: dict, region: str, question: str) -> str:
    target = case['assessment_target']
    system = ('You assess technology readiness from technical reports. Answer strictly from the report text. '
              'Reply with Yes or No.')
    user = (f"Assessed technology ({target.get('type')}): {target.get('description')}\n"
            f"Intended application: {case.get('intended_application', '')}\n"
            f"Intended environment: {case.get('intended_environment', '')}\n\n"
            f"Report excerpt:\n\"\"\"\n{region}\n\"\"\"\n\n"
            f"Question: {question}\nAnswer Yes or No.")
    messages = [dict(role='system', content=system), dict(role='user', content=user)]
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


class LLMProbe:
    def __init__(self, catalog_id: str, device: str = 'cuda:0'):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
        repo, revision, nf4 = CATALOG[catalog_id]
        folder = Path(os.environ['APCTT_MODEL_STORE']) / repo / revision
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        kwargs = dict(local_files_only=True, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if nf4:
            from transformers import BitsAndBytesConfig
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                                               bnb_4bit_compute_dtype=torch.bfloat16)
            kwargs['device_map'] = {'': 0}
            self.model = AutoModelForCausalLM.from_pretrained(folder, **kwargs).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(folder, **kwargs).to(device).eval()
        self.device = next(self.model.parameters()).device
        self.yes = [self.tokenizer.encode(w, add_special_tokens=False)[0] for w in ('Yes', ' Yes', 'yes')]
        self.no = [self.tokenizer.encode(w, add_special_tokens=False)[0] for w in ('No', ' No', 'no')]
        self.catalog_id = catalog_id

    def answer(self, case: dict, region: str, deadline=None) -> dict:
        import torch
        out = {}
        with torch.inference_mode():
            for name, question in QUESTIONS:
                if deadline is not None:
                    deadline('LLM probe')
                prompt = build_prompt(self.tokenizer, case, region, question)
                ids = self.tokenizer(prompt, return_tensors='pt').to(self.device)
                logits = self.model(**ids).logits[0, -1].float()
                lp = torch.log_softmax(logits, -1)
                y = torch.logsumexp(lp[self.yes], 0); n = torch.logsumexp(lp[self.no], 0)
                out[name] = float(max(-12., min(12., (y - n).item())))
        return out

    def layer_state(self, case: dict, region: str, question: str, layer: int, pool: str):
        """One hidden layer for the layer head (phase 20): mean over prompt tokens or the last token, rounded to float16 like the
        training features (scripts/phase20/layer_features.py)."""
        import numpy as np
        import torch
        with torch.inference_mode():
            ids = self.tokenizer(build_prompt(self.tokenizer, case, region, question), return_tensors='pt').to(self.device)
            # Base transformer only: no vocabulary logits for every token (~0.9 GiB on long prompts; one CUDA OOM under the 8 GiB
            # cap in harness s21), and all hidden states only when an inner layer is asked for.
            last = layer == self.model.config.num_hidden_layers
            out = self.model.model(**ids, output_hidden_states=not last)
            hs = (out.last_hidden_state if last else out.hidden_states[layer])[0].float()
            v = hs.mean(0) if pool == 'mean' else hs[-1]
        return v.cpu().numpy().astype(np.float16).astype(np.float64)

    def close(self):
        import torch
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
