"""Independent BM25 retrieval, optional offline neural fusion, conservative entailment.

Rules use criterion descriptions, never their IDs or ordering. Retrieval similarity alone
cannot establish entailment. Neural scores only re-rank evidence that passes scope/rule gates.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .extractor import PhysicalPage, VerbatimSpan
from .scope_ledger import ScopeLedger, normalized, tokens


def criterion_kind(description: str) -> str:
    text = description.lower()
    if 'evidence matches' in text or 'not a different element' in text:
        return 'target'
    if 'environment and test article' in text or 'configuration or fidelity' in text:
        return 'environment'
    if 'compares measured performance' in text or 'quantified results against requirements' in text:
        return 'requirements'
    match = re.search(r'\btrl\s*([1-9])\b', text)
    return 'level_' + match[1] if match else 'unknown'


ARTIFACTS = {
    'level_1': 'a target-specific scientific principle with observations or literature support',
    'level_2': 'a practical target application and explanation of its working concept',
    'level_3': 'analytical or laboratory results demonstrating the target critical function',
    'level_4': 'an explicit laboratory test of the target component/breadboard and its results',
    'level_5': 'target component validation results in a representative simulated or relevant environment',
    'level_6': 'a representative integrated target model/prototype demonstration in a relevant environment',
    'level_7': 'a near-final target prototype demonstration in the actual operational environment, not retrospective calibration or planned use',
    'level_8': 'completion and qualification of the final target configuration against its requirements',
    'level_9': 'successful actual target mission use/deployment with a stated period, not historical input data or a proposed application',
    'requirements': 'measured target performance compared with stated acceptance criteria and an explicit met/failed outcome',
    'environment': 'test conditions and the tested target configuration/fidelity relative to intended use',
    'target': 'evidence explicitly attributable to the requested target/version rather than a parent model or unrelated feature',
    'unknown': 'a test or artifact entailing the configured criterion description',
}
EXPANSIONS = {
    'level_1': 'principles equation physical theory observations studies',
    'level_2': 'application computes calculates software model purpose',
    'level_3': 'results analytical simulated output example demonstration',
    'level_4': 'laboratory tested breadboard results',
    'level_5': 'calibrated observed simulated measured validation results',
    'level_6': 'calibrated model prototype demonstrated simulated results',
    'level_7': 'prototype demonstrated actual operational environment',
    'level_8': 'released completed tested compatibility requirements qualified',
    'level_9': 'deployed recorded storm mission operations during locations',
    'requirements': 'criteria satisfactory performance measured compared NSE RMSE bias',
    'environment': 'conditions configuration version calibration environment',
    'target': 'software coupled version model workflow system',
}


class BM25:
    def __init__(self, texts: list[str]):
        self.docs = [Counter(tokens(normalized(t))) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / max(1, len(texts)) or 1.
        df = Counter(w for doc in self.docs for w in doc)
        self.idf = {w: math.log(1 + (len(texts) - n + .5) / (n + .5)) for w, n in df.items()}

    def scores(self, query: str) -> list[float]:
        words = set(tokens(query))
        return [sum(self.idf.get(w, 0) * doc.get(w, 0) * 2.5 /
                    (doc.get(w, 0) + 1.5 * (.25 + .75 * size / self.avg))
                    for w in words if w in doc)
                for doc, size in zip(self.docs, self.lengths)]


class NeuralScorer:
    """No network, no weight copies. Missing store/dependencies => zero neural weight."""
    def __init__(self, settings: dict):
        self.encoder = self.nli = None
        self.diagnostics = []
        self.load_seconds = 0.
        self.score_seconds = 0.
        self.encoder_forward_calls = self.nli_forward_calls = self.score_calls = self.pair_count = 0
        self.device = 'cpu'
        self.requested_device = settings.get('neural_device', 'cpu')
        self.precision = settings.get('neural_precision', 'auto')
        if self.precision not in ('auto', 'float32', 'float16', 'bfloat16'):
            raise ValueError('Unsupported neural_precision')
        if self.requested_device not in ('cpu', 'cuda', 'cuda:0', 'auto'):
            raise ValueError('neural_device must be cpu, cuda, cuda:0, or auto')
        self.rerank_top_k = max(1, min(16, int(settings.get('neural_top_k', 3))))
        self.cpu_threads = max(1, min(4, int(settings.get('neural_cpu_threads', 4))))
        self.weight = float(settings.get('neural_weight', .15))
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError('neural_weight must be finite and nonnegative')
        started = perf_counter()
        store = os.environ.get('APCTT_MODEL_STORE')
        if not store or not self.weight:
            self.diagnostics.append('zero-weight CPU path: no model store or neural_weight=0')
            return
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
        os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
        root = Path(store)
        for model_id, repo, revision in [
            ('encoder', 'sentence-transformers/all-MiniLM-L6-v2', '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'),
            ('nli', 'MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c', 'bddf8c5411c34ac3565e16e04384fd68b2618dda')]:
            config_file = root / repo / revision / 'config.json'
            folders = [config_file] if config_file.is_file() else []
            for config in folders:
                folder = config.parent
                if not (list(folder.glob('*.safetensors')) or list(folder.glob('pytorch_model*.bin'))):
                    continue
                try:
                    import torch
                    from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
                    torch.set_num_threads(self.cpu_threads)
                    self.device = ('cuda:0' if self.requested_device != 'cpu' and torch.cuda.is_available() else 'cpu')
                    if settings.get('fast_tokenizer_json', False):
                        import json
                        from transformers import PreTrainedTokenizerFast
                        special = json.loads((folder/'special_tokens_map.json').read_text(encoding='utf-8'))
                        special = {k: (v.get('content') if isinstance(v,dict) else v) for k,v in special.items()}
                        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(folder/'tokenizer.json'), model_max_length=512, **special)
                        tokenizer.model_input_names = ['input_ids','attention_mask'] if model_id=='nli' else ['input_ids','token_type_ids','attention_mask']
                    else:
                        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
                    cls = AutoModel if model_id == 'encoder' else AutoModelForSequenceClassification
                    dtype = torch.float32
                    if self.device == 'cuda:0' and self.precision != 'float32':
                        dtype = (torch.bfloat16 if self.precision in ('auto', 'bfloat16') and torch.cuda.is_bf16_supported()
                                 else torch.float16)
                    if settings.get('fast_tokenizer_json', False) and self.device=='cuda:0':
                        model = cls.from_pretrained(folder, local_files_only=True, torch_dtype=dtype, device_map={'':self.device}).eval()
                    else:
                        model = cls.from_pretrained(folder, local_files_only=True, torch_dtype=dtype).to(self.device).eval()
                    setattr(self, model_id, (tokenizer, model))
                    self.diagnostics.append(f'loaded offline {repo}/{folder.name}')
                except Exception as exc:  # corrupt weights raise library-specific errors (e.g. SafetensorError), not only OSError/RuntimeError
                    self.diagnostics.append(f'{model_id} disabled: {type(exc).__name__}')
                break
        self.load_seconds = perf_counter() - started

    def scores(self, queries: str | list[str], texts: list[str]) -> list[float]:
        """Score aligned criterion/span pairs in ONE forward per available model.

        A string query remains supported for callers ranking one criterion. Deduplicating
        encoder inputs is safe: each pair still gets its own aligned NLI classification.
        """
        queries = [queries] * len(texts) if isinstance(queries, str) else list(queries)
        if len(queries) != len(texts):
            raise ValueError('Each candidate text requires one aligned query')
        scores = [0.] * len(texts)
        if not texts or (self.encoder is None and self.nli is None):
            return scores
        import torch
        self.score_calls += 1
        self.pair_count += len(texts)
        started = perf_counter()
        with torch.inference_mode():
            if self.encoder:
                tokenizer, model = self.encoder
                unique = list(dict.fromkeys(queries + texts))
                positions = {text: i for i, text in enumerate(unique)}
                encoded = tokenizer(unique, padding=True, truncation=True,
                                    max_length=192, return_tensors='pt').to(self.device)
                hidden = model(**encoded).last_hidden_state
                self.encoder_forward_calls += 1
                mask = encoded['attention_mask'].unsqueeze(-1)
                vectors = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                vectors = torch.nn.functional.normalize(vectors, dim=1)
                scores = (vectors[[positions[t] for t in texts]] *
                          vectors[[positions[q] for q in queries]]).sum(-1).tolist()
            if self.nli:
                tokenizer, model = self.nli
                encoded = tokenizer(texts, queries, padding=True, truncation=True,
                                    max_length=192, return_tensors='pt').to(self.device)
                probabilities = model(**encoded).logits.softmax(-1)
                self.nli_forward_calls += 1
                labels = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
                entail = next((v for k, v in labels.items() if k == 'entailment'), None)
                if entail is not None:
                    scores = [(a + b) / (2 if self.encoder else 1)
                              for a, b in zip(scores, probabilities[:, entail].tolist())]
        self.score_seconds += perf_counter() - started
        return scores

    def close(self):
        self.encoder = self.nli = None


@dataclass(frozen=True)
class Candidate:
    span: VerbatimSpan
    score: float
    strength: float
    explanation: str


class RetrieverVerifier:
    def __init__(self, criteria: list[dict], neural: NeuralScorer):
        self.criteria, self.neural = criteria, neural

    def _entails(self, kind: str, span: VerbatimSpan, page: str, ledger: ScopeLedger):
        scope = ledger[span]
        text = normalized(span.raw_slice)
        if not scope.eligible or span.is_bare_trl_assertion:
            return 0., '', False
        numeric = bool(re.search(r'\d', text))
        empirical = scope.empirical
        model = bool(re.search(r'\bmodel|\bprms|\bp2s|\bdsas|simulation|hydraulic', text))
        outcome = bool(re.search(r'results|accurac|performance|satisfactory|\brmse\b|\bnse\b|error|agreed|computed|simulat|record', text))
        relevant = bool(re.search(r'river|watershed|subwatershed|basin|streamflow|shoreline|coast|flood|field|relevant environment', page))
        past = bool(re.search(r'was|were|has been|had been|\btested\b|\breleased\b|\bdeployed\b|\bdemonstrated\b|\brecorded\b|\bcalibrated\b', text))
        # Explicit negation must refute this target criterion; absence never means "not met".
        negation = {
            'level_4': r'(?:not|never) (?:been )?(?:tested|validated) in (?:a |the )?laboratory',
            'level_5': r'(?:failed|did not pass).*relevant.environment.*(?:validation|test)',
            'level_6': r'(?:prototype|integrated model).*(?:failed|did not pass).*(?:demonstration|validation)',
            'level_7': r'prototype.*(?:not|never) (?:been )?demonstrated.*operational',
            'level_8': r'(?:final system|qualification).*(?:failed qualification|not qualified|requirements were not met)',
            'level_9': r'(?:system|mission).*(?:never deployed|failed to operate|mission failed)',
        }.get(kind)
        contradicted = bool(negation and re.search(negation, text)) and not scope.component_loss
        strength, why = 0., ''
        if kind == 'level_1':
            if re.search(r'equation|physical(?:ly)? based|energy balance|mass balance|heat transport|principle|theory|regression|manning', text):
                strength, why = .8, 'Scientific/analytical basis is described for the target.'
        elif kind == 'level_2':
            if re.search(r'calculat|comput|simulat|coupl|monitor|provid|predict', text) and re.search(r'software|model|map|rate|water|temperature|stream|sensor|shoreline', text):
                strength, why = .85, 'Working concept and practical target application are described.'
        elif kind == 'level_3':
            if model and empirical and outcome and (past or numeric):
                strength, why = .85, 'Target analytical execution/results demonstrate the critical function.'
            if ledger.software_functional_exemplar and re.search(r'coupl|integrat|executes?|input.*output|example.*data', text):
                strength, why = .87, 'Software analogy (D81): a delivered integrated implementation includes example inputs and an executable input/output workflow; this establishes functional proof, not field calibration.'
        elif kind == 'level_4':
            if re.search(r'\blaborator(?:y|ies)\b|\bbench(?:top)?\b', text) and empirical and outcome and past:
                strength, why = .9, 'An explicit laboratory test and results are reported.'
            if ledger.software_functional_exemplar and re.search(r'coupl|integrat|script|source code|example.*data|executes?', text):
                strength, why = .88, 'Controlled-software analogy (D81): implemented functional integration, supplied example inputs and a documented executable workflow jointly support this judgment. This is an artifact-based analogy, not a claim of explicitly measured laboratory performance.'
        elif kind in ('level_5', 'level_6'):
            validation = (model and empirical and relevant and outcome and past and
                          bool(re.search(r'calibrat|validat|demonstrat|compar|observ|evaluat|test', text)))
            if kind == 'level_5' and validation:
                strength, why = .88, 'Target model calibration/validation results in relevant conditions; fitting or partial validation alone does not establish an integrated demonstration.'
            if scope.representative_demonstration and relevant and (validation or empirical):
                strength, why = .9, 'Representative target demonstration: positive model-level performance assessment, executed field-event hydraulic model, or measured integrated prototype test; not merely fitted statistics or calibration coverage.'
        elif kind == 'level_7':
            if re.search(r'prototype|near.final|final configuration', text) and re.search(r'operational|actual environment|field', text) and past and empirical:
                strength, why = .9, 'Near-final prototype demonstration in an actual operational environment.'
            implemented_portal = bool(re.search(r'(?:equations?|models?|tools?).*(?:implemented|incorporated|integrated|included).*(?:streamstats|web.application|web.based tool)|(?:streamstats|web application).*(?:incorporates|implements|integrates|includes).*equations?', text)) and not re.search(r'will be|proposed|planned', text)
            monitoring_demo = ledger.integrated_estimation_system and bool(re.search(r'monitors?.*(?:deployed|operated|recorded)|continuous.*observ', text)) and past
            field_workflow = ('workflow' in ledger.target_text and bool(re.search(r'dem|survey', ledger.target_text))
                              and bool(re.search(r'survey|dem|campaign', text)) and empirical and past
                              and bool(re.search(r'\b(?:19|20)\d{2}\b|reaches|study sites', page)))
            if (scope.operational_integration and ledger.validated_model) or implemented_portal or field_workflow or monitoring_demo:
                strength, why = .9, 'Software/product analogy (D81): the target product/workflow was demonstrated in actual field conditions or implemented in an operational decision-support application. This is integration/demonstration, not proof of successful operation of the complete final system over a period.'
        elif kind == 'level_8':
            compatible = bool(re.search(r'tested for compatibility', text) and re.search(r'v(?:ersion)?\s*\d|\bv\d', text))
            qualified = bool(re.search(r'qualified|qualification|acceptance test', text) and re.search(r'completed|final|met|passed', text))
            if past and (compatible or qualified):
                strength, why = .94, 'Version-specific final configuration qualification/compatibility testing is reported.'
        elif kind == 'level_9':
            if scope.actual_operation and not scope.historical_calibration and past and relevant:
                # Period and successful mission output must be evidenced on the cited page.
                period = bool(re.search(r'\b(?:19|20)\d{2}\b|during (?:the )?(?:storm|hurricane)|\d+ (?:days|months|years)', page))
                success = bool(re.search(r'record|data.*(?:collected|relayed)|collected|used successfully', page))
                target_operation = bool(re.search(r'deployed|operated|used successfully', text))
                # An instrument's operation is not operation of an assessed software/DEM workflow.
                if ledger.assessed_software_product:
                    target_operation &= bool(re.search(r'(?:model|software|workflow|maps?|product|tool).{0,60}(?:used|deployed|operated)|(?:used|deployed|operated).{0,40}(?:model|software|workflow|maps?|product|tool)', text))
                if ledger.integrated_estimation_system:
                    target_operation &= bool(re.search(r'regression|estimat|complete system|full system', text))
                if period and success and target_operation:
                    strength, why = .96, 'Actual dated mission deployment with recorded/delivered output; individual component losses are field conditions, not a system-wide veto.'
        elif kind == 'requirements':
            comparison = bool(re.search(r'criteria|acceptance|requirement|threshold', text))
            measured = bool(re.search(r'performance|\bnse\b|\brsr\b|\brmse\b|bias|measured|statistical measures', text))
            stated = bool(re.search(r'\b(?:met|not met|satisfactory|unsatisfactory|failed|passed|exceeded|below|above)\b', text))
            if comparison and measured and stated:
                strength, why = .96, 'Measured target performance is compared with stated criteria and an outcome is given; partial failure still satisfies this reporting criterion.'
        elif kind == 'environment':
            configuration = bool(re.search(r'version|\bv\d|parameter|configuration|sensor|hydrograph|boundary|calibrat|interval', text))
            condition = bool(re.search(r'\d|windows|arcgis|prefire|postfire|prototype|breadboard|production', text))
            if configuration and condition and (empirical or re.search(r'require|condition|configuration', text)):
                strength, why = .85, 'Test article/configuration and representative conditions are specified.'
        elif kind == 'target':
            if scope.attribution >= .65 and re.search(r'coupl|calculat|comput|simulat|calibrat|deploy|software|monitor', text):
                strength, why = .9, 'The cited passage concerns the requested target, not only its parent project.'
        # Literal failures of one metric do not negate a whole readiness level; an explicit
        # system-level failed qualification does. C10 records the comparison either way.
        if kind in ('level_5', 'level_6', 'level_7', 'level_8', 'level_9') and model and not scope.component_loss:
            if kind in ('level_5', 'level_6'):
                contradicted |= scope.acceptance_outcome == 'overall_failure'
            if scope.acceptance_outcome == 'failed_metric':
                # A failed validation result still documents C05 testing, but alone does not
                # demonstrate a successful representative prototype. Other positive spans
                # remain eligible; partial failure is never a document-wide veto.
                strength = 0. if kind == 'level_6' else strength * .8
        if contradicted:
            return 0., 'Explicit target-specific contradiction of this criterion.', True
        return strength, why, False

    def evaluate(self, pages: tuple[PhysicalPage, ...], ledger: ScopeLedger) -> dict:
        spans = [s for p in pages for s in p.spans]
        span_index = BM25([s.raw_slice for s in spans])
        page_index = BM25([p.raw_text for p in pages])
        page_positions = {(p.document_id, p.physical_page): n for n, p in enumerate(pages)}
        normalized_pages = [normalized(p.raw_text) for p in pages]
        statuses, evidence, missing, rationales, details = {}, {}, {}, {}, {}
        groups, queries, texts = [], [], []
        for criterion in self.criteria:
            cid, description = criterion['criterion_id'], criterion['description']
            kind = criterion_kind(description)
            query = description + ' ' + EXPANSIONS.get(kind, '') + ' ' + ledger.target
            span_scores, page_scores = span_index.scores(query), page_index.scores(query)
            candidates, negatives = [], []
            for i, span in enumerate(spans):
                pidx = page_positions[(span.document_id, span.physical_page)]
                strength, why, negative = self._entails(kind, span, normalized_pages[pidx], ledger)
                if negative:
                    negatives.append(span)
                if not strength or not 45 <= len(span.raw_slice) <= 360:
                    continue
                scope = ledger[span]
                # Citation 1 privileges direct attribution + empirical, self-contained prose.
                self_contained = float(bool(re.match(r'[A-Z0-9]', span.raw_slice)))
                score = (5 * strength + 3 * scope.attribution + 1.2 * scope.empirical +
                         .5 * self_contained + .06 * span_scores[i] + .02 * page_scores[pidx])
                local = normalized(span.raw_slice)
                if kind == 'level_9':
                    score += 1.5 * bool(re.search(r'\bdeployed\b.*\b(?:locations|sites)\b', local))
                    score += 2. * bool(re.search(r'continuously record|continuous recording|successfully', local))
                if kind in ('level_5', 'level_6', 'requirements'):
                    score += 1.8 * bool(re.search(r'\d', local) and re.search(r'\bnse\b|\brsr\b|\brmse\b|error|difference|satisfactory|agreed', local))
                candidates.append(Candidate(span, score, strength, why))
            candidates.sort(key=lambda c: (-c.score, c.span.document_id, c.span.physical_page, c.span.start_char))
            rerank = candidates[:self.neural.rerank_top_k]
            start = len(texts)
            queries.extend([description] * len(rerank))
            texts.extend(c.span.raw_slice for c in rerank)
            groups.append((cid, kind, candidates, negatives, start, len(rerank)))

        # All criteria contribute their top-K eligible spans before either model runs.
        neural = self.neural.scores(queries, texts) if texts else []
        if len(neural) != len(texts):
            raise ValueError('Neural scorer returned misaligned candidate scores')
        for cid, kind, candidates, negatives, start, count in groups:
            if candidates:
                rerank = candidates[:count]
                candidates[:count] = [Candidate(c.span, c.score + self.neural.weight * n, c.strength, c.explanation)
                                      for c, n in zip(rerank, neural[start:start + count])]
                candidates.sort(key=lambda c: (-c.score, c.span.document_id, c.span.physical_page, c.span.start_char))
                chosen, seen = [], set()
                for candidate in candidates:
                    locator = (candidate.span.document_id, candidate.span.physical_page)
                    if locator in seen:
                        continue
                    seen.add(locator)
                    chosen.append(candidate)
                    if len(chosen) == 3:
                        break
                statuses[cid] = 'met'
                evidence[cid] = [dict(document_id=c.span.document_id, page=c.span.physical_page,
                                      supporting_span=c.span.raw_slice) for c in chosen]
                rationales[cid] = chosen[0].explanation
                details[cid] = dict(kind=kind, strength=chosen[0].strength,
                                    conflict=bool(negatives), selected=[c.span.serialize(
                                        pages[page_positions[(c.span.document_id, c.span.physical_page)]].raw_text)
                                        for c in chosen])
            elif negatives:
                statuses[cid], evidence[cid] = 'not met', []
                rationales[cid] = 'Explicit in-scope evidence refutes the configured criterion.'
                details[cid] = dict(kind=kind, strength=0., conflict=False,
                                    contradictions=[s.serialize(pages[page_positions[(s.document_id, s.physical_page)]].raw_text) for s in negatives[:3]])
            else:
                statuses[cid], evidence[cid] = 'insufficient evidence', []
                missing[cid] = f'For {ledger.target}, the supplied report lacks {ARTIFACTS[kind]}.'
                details[cid] = dict(kind=kind, strength=0., conflict=False)
        return dict(criterion_status=statuses, evidence_reference=evidence,
                    missing_evidence=missing, criterion_rationale=rationales, details=details)
