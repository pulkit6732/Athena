"""Catalogue-LLM evidence judge (pointwise yes/no log-odds, nothing generated).

It only reorders verbatim candidate passages the ranker already accepted for a criterion; it never writes text,
never touches the TRL, and every failure falls back to the existing ranking. Prompt and scoring follow the
development experiment that was validated against silver anchors and a blind first-quote comparison.
"""
from __future__ import annotations
import math

from .llm_probe import LLMProbe, build_prompt as build_probe_prompt

SYSTEM = 'You are a careful technology-readiness assessor. You answer only Yes or No.'
# Stage question behind the gate in assets/athena_lowgate_v2.json (the wording must match the question the gate was fitted on).
STAGE_QUESTION = ('Which best describes the most advanced stage that the assessed technology reached in this report? '
                  'A) only an idea, concept, theory, framework, conceptual model or literature synthesis; '
                  'B) developed and tested only in a laboratory, on synthetic data or by desktop analysis; '
                  'C) applied to a real study area or field site and evaluated against observations, but not yet a delivered operational product; '
                  'D) a completed product or service that is delivered or used operationally. Answer with a single letter: A, B, C or D.')
STAGE_LETTERS = ('A', 'B', 'C', 'D')

def build_prompt(tokenizer, target: str, criterion: str, passage: str) -> str:
    user = (f'Assessed technology: {target}\n\nCriterion: {criterion}\n\nPassage from the report:\n"""{passage[:1200]}"""\n\n'
            'Does this passage, by itself, describe completed work on the assessed technology that supports the criterion? '
            'Descriptions of plans, future work, other technologies, captions, or only the readiness level itself do NOT count. Answer Yes or No.')
    messages = [dict(role='system', content=SYSTEM), dict(role='user', content=user)]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class EvidenceJudge:
    def __init__(self, catalog_id: str):
        self.probe = LLMProbe(catalog_id)
        self.probe.tokenizer.padding_side = 'left'
        self.catalog_id = catalog_id

    def support(self, target: str, criterion: str, passages: list[str], context=None, stop_ms: int = 20000, batch: int = 8):
        """Probability-like support score per passage in [0, 1]; None for passages not judged before the time limit."""
        import torch
        tok, model, device = self.probe.tokenizer, self.probe.model, self.probe.device
        yes, no = self.probe.yes[0], self.probe.no[0]
        out: list = [None] * len(passages)
        with torch.inference_mode():
            for start in range(0, len(passages), batch):
                if context is not None and context.remaining_ms() < stop_ms:
                    break
                texts = [build_prompt(tok, target, criterion, p) for p in passages[start:start + batch]]
                enc = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=900).to(device)
                lg = model(**enc).logits[:, -1, :].float()
                for k, d in enumerate((lg[:, yes] - lg[:, no]).tolist()):
                    out[start + k] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, d))))
        return out

    def stage_log_probs(self, case: dict, region: str) -> dict:
        """Log-softmax over the answer letters A-D of the stage question for the report's summary region; nothing is generated."""
        import torch
        p = self.probe
        letters = [p.tokenizer.encode(x, add_special_tokens=False)[0] for x in STAGE_LETTERS]
        with torch.inference_mode():
            ids = p.tokenizer(build_probe_prompt(p.tokenizer, case, region, STAGE_QUESTION), return_tensors='pt').to(p.device)
            lp = torch.log_softmax(p.model(**ids).logits[0, -1].float()[letters], -1)
        return {x: round(float(v), 4) for x, v in zip(STAGE_LETTERS, lp)}
    def close(self):
        self.probe.close()

