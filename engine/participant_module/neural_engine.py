"""MIT: label-free dense/BM25 retrieval, contrastive NLI and learned readiness.

There are NO ScopeLedger/_entails eligibility gates in this path. Linguistic counts and
section tags are features, never vetoes. Only quote-length/offset requirements filter spans.
Every valid span is embedded; large reports use bounded encoder microbatches to fit 8 GB.
All selected criterion/attribution NLI pairs share one forward pass.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from time import perf_counter

import torch
from torch.nn import functional as F

from .neural_head import AthenaReadinessHead, FEATURE_NAMES, FEATURE_DIM, ordinal_probabilities
from .retriever_verifier import BM25, NeuralScorer, criterion_kind
from .scope_ledger import tokens, normalized


class NeuralEngine:
    def __init__(self, criteria, settings, asset_root=None, *, models=None, require_head=True):
        self.criteria, self.settings = criteria, settings
        self.models = models or NeuralScorer(settings)
        if self.models.encoder is None or self.models.nli is None:
            raise RuntimeError('Neural mode requires both pinned offline models in APCTT_MODEL_STORE; no silent regex fallback')
        self.top_k = max(1, min(4, int(settings.get('neural_top_k', 2))))
        self.encoder_batch_size = max(16, min(1024, int(settings.get('encoder_batch_size', 256))))
        self.max_length = 192
        self.head = None
        self.calibration = dict(ordinal_temperature=1., criterion_temperature=1., abstention_temperature=1., criterion_threshold=.5)
        self.checkpoint_metadata = {}
        self.last = {}
        if require_head:
            root = Path(asset_root).resolve()
            path = (root / settings.get('neural_head', 'athena_readiness_head.pt')).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Neural head must be inside asset_root')
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if checkpoint['format'] != 'athena-readiness-v1' or checkpoint['feature_names'] != list(FEATURE_NAMES):
                raise ValueError('Unsupported neural head/feature contract')
            self.head = AthenaReadinessHead(**checkpoint['architecture'])
            self.head.load_state_dict(checkpoint['state_dict'], strict=True)
            self.head.eval()
            self.calibration.update(checkpoint['calibration'])
            self.checkpoint_metadata = checkpoint['provenance']

    def _embed(self, texts):
        tokenizer, model = self.models.encoder
        # Repeated headers are encoded only once; every span retains its original locator.
        unique = list(dict.fromkeys(texts))
        positions = {text: i for i, text in enumerate(unique)}
        vectors = []
        for start in range(0, len(unique), self.encoder_batch_size):
            encoded = tokenizer(unique[start:start + self.encoder_batch_size], padding=True, truncation=True,
                                max_length=self.max_length, return_tensors='pt').to(self.models.device)
            hidden = model(**encoded).last_hidden_state
            mask = encoded['attention_mask'].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            vectors.append(F.normalize(pooled.float(), dim=-1).cpu())
            self.models.encoder_forward_calls += 1
        all_vectors = torch.cat(vectors)
        return all_vectors[[positions[t] for t in texts]], len(unique)

    def _nli(self, premises, hypotheses):
        tokenizer, model = self.models.nli
        pairs = list(dict.fromkeys(zip(premises, hypotheses)))
        pair_positions = {pair: i for i, pair in enumerate(pairs)}
        encoded = tokenizer([p for p,h in pairs], [h for p,h in pairs], padding=True, truncation=True,
                            max_length=self.max_length, return_tensors='pt').to(self.models.device)
        logits = model(**encoded).logits.float()
        self.last_unique_nli_pairs = len(pairs)
        self.models.nli_forward_calls += 1
        labels = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
        if 'entailment' not in labels:
            raise ValueError('NLI config must name its entailment class')
        # Catalogue model is binary (entailment/not_entailment); do not invent a neutral
        # or contradiction probability. Missing classes are represented by zero features.
        probs = logits.softmax(-1).cpu()
        result = torch.zeros(len(pairs), 3)
        for dest, label in enumerate(('entailment', 'neutral', 'contradiction')):
            if label in labels:
                result[:, dest] = probs[:, labels[label]]
        return result[[pair_positions[pair] for pair in zip(premises, hypotheses)]]

    @staticmethod
    def _linguistic(span, target_words, page_count, kind):
        text = normalized(span.raw_slice)
        words = re.findall(r'[a-z]+|\d+(?:\.\d+)?', text)
        n = max(1, len(words))
        empirical = sum(w.startswith(('calibrat','validat','measur','observ','test','demonstrat','deploy','record','evaluat','comput','collect')) for w in words) / n
        future = sum(w in ('will','would','could','planned','proposed','future') for w in words) / n
        negative = sum(w in ('not','no','failed','failure','unsatisfactory','without','limited') for w in words) / n
        overlap = len(target_words & set(tokens(text))) / max(1, len(target_words))
        level = int(kind.split('_')[1]) / 9 if kind.startswith('level_') else 0.
        return [overlap, sum(w[0].isdigit() for w in words)/n, empirical, future, negative,
                float(span.section_type == 'references_or_ack'), float(span.section_type == 'results_or_validation'),
                float(span.section_type == 'limitations_or_beta'), float(span.section_type == 'methods_or_design'),
                float(span.section_type == 'abstract_or_summary'), float(span.is_table), float(span.is_bare_trl_assertion),
                span.physical_page/max(1, page_count), level, float(kind == 'requirements'),
                float(kind == 'environment'), float(kind == 'target')]

    @torch.inference_mode()
    def features(self, pages, case):
        started = perf_counter()
        self.models.encoder_forward_calls = self.models.nli_forward_calls = 0
        self.models.score_calls = self.models.pair_count = 0
        spans = [s for p in pages for s in p.spans if 45 <= len(s.raw_slice) <= 360]
        c = len(self.criteria)
        x = torch.zeros(c, self.top_k, FEATURE_DIM)
        mask = torch.zeros(c, self.top_k, dtype=torch.bool)
        selected = [[] for _ in self.criteria]
        if not spans:
            self.last = dict(spans_embedded=0, unique_encoder_inputs=0, encoder_forwards=0, nli_forwards=0, nli_pairs=0,
                             feature_seconds=perf_counter()-started, max_length=192)
            return dict(features=x, mask=mask, selected=selected, stats=self.last)
        target = case['assessment_target']['description']
        environment = case.get('intended_environment', '')
        queries = [f'For {target} in {environment}: {criterion["description"]}' for criterion in self.criteria]
        attribution = f'This passage reports completed empirical testing, validation, or operational results for {target} itself, rather than planned future work or background literature.'
        texts = [s.raw_slice for s in spans]
        vectors, unique_count = self._embed(texts + queries + [target])
        dense = vectors[len(spans):len(spans)+c] @ vectors[:len(spans)].T
        target_dense = vectors[-1] @ vectors[:len(spans)].T
        bm25 = BM25(texts)
        records, premises, hypotheses = [], [], []
        target_words = set(tokens(normalized(target)))
        count_by_doc = {p.document_id: max(q.physical_page for q in pages if q.document_id == p.document_id) for p in pages}
        for j, criterion in enumerate(self.criteria):
            lexical = torch.tensor(bm25.scores(queries[j]))
            lexical = lexical / lexical.max().clamp_min(1)
            retrieval = .55 * dense[j] + .35 * lexical + .1 * target_dense
            order = retrieval.argsort(descending=True).tolist()
            seen = set()
            for i in order:
                span = spans[i]
                locator = (span.document_id, span.physical_page)
                if locator in seen:
                    continue
                seen.add(locator)
                k = len(selected[j])
                selected[j].append(span)
                records.append((j, k, i, float(lexical[i])))
                premises.extend([span.raw_slice, span.raw_slice])
                hypotheses.extend([queries[j], attribution])
                if len(selected[j]) == self.top_k:
                    break
        probabilities = self._nli(premises, hypotheses)
        for r, (j, k, i, lexical) in enumerate(records):
            span = spans[i]
            kind = criterion_kind(self.criteria[j]['description'])
            values = (probabilities[2*r].tolist() + probabilities[2*r+1].tolist() +
                      [float(dense[j, i]), float(target_dense[i]), lexical] +
                      self._linguistic(span, target_words, count_by_doc[span.document_id], kind))
            assert len(values) == FEATURE_DIM
            x[j, k] = torch.tensor(values)
            mask[j, k] = True
        self.models.score_calls = 1
        self.models.pair_count = len(premises)
        self.models.score_seconds = perf_counter() - started
        self.last = dict(spans_embedded=len(spans), unique_encoder_inputs=unique_count,
                         encoder_forwards=self.models.encoder_forward_calls, nli_forwards=self.models.nli_forward_calls,
                         nli_pairs=len(premises), unique_nli_pairs=self.last_unique_nli_pairs,
                         feature_seconds=self.models.score_seconds, max_length=192,
                         encoder_batch_size=self.encoder_batch_size)
        return dict(features=x, mask=mask, selected=selected, stats=self.last)

    @torch.inference_mode()
    def evaluate(self, pages, case):
        if self.head is None:
            raise RuntimeError('Inference requires the team-trained readiness head')
        packet = self.features(pages, case)
        x, mask, selected = packet['features'], packet['mask'], packet['selected']
        out = self.head(x.unsqueeze(0), mask.unsqueeze(0))
        calibration = self.calibration
        probabilities = ordinal_probabilities(out['ordinal_logits'], calibration['ordinal_temperature'],
                                                calibration.get('ordinal_offset', 0.))[0].tolist()
        q = float((out['abstention_logit'] / calibration['abstention_temperature']).sigmoid()[0])
        supports = (out['criterion_logits'][0] / calibration['criterion_temperature']).sigmoid()
        statuses, evidence, missing, rationales, details = {}, {}, {}, {}, {}
        for j, criterion in enumerate(self.criteria):
            cid = criterion['criterion_id']
            support = float(supports[j])
            order = out['span_weights'][0, j].argsort(descending=True).tolist()
            chosen = [selected[j][i] for i in order if i < len(selected[j])][:3]
            met = bool(chosen) and support >= calibration['criterion_threshold']
            statuses[cid] = 'met' if met else 'insufficient evidence'
            # The pinned binary NLI model has no explicit contradiction class. Low
            # entailment is absence/uncertainty, NOT proof that a criterion is not met.
            evidence[cid] = [dict(document_id=s.document_id, page=s.physical_page, supporting_span=s.raw_slice)
                             for s in chosen] if met else []
            if met:
                rationales[cid] = 'The trained evidence pooling/calibration network supports the criterion using retrieved target-conditioned NLI evidence; quotes are unchanged extractor slices.'
            else:
                missing[cid] = f'For {case["assessment_target"]["description"]}, calibrated neural evidence is insufficient for: {criterion["description"]}'
            detail = dict(kind=criterion_kind(criterion['description']), strength=support, conflict=False)
            if met:
                detail['selected'] = [s.serialize(next(p.raw_text for p in pages if p.document_id == s.document_id and p.physical_page == s.physical_page)) for s in chosen]
            detail['candidate_scores'] = [dict(page=s.physical_page, criterion_nli=float(x[j,k,0]), attribution_nli=float(x[j,k,3]),
                                                learned_weight=float(out['span_weights'][0,j,k])) for k,s in enumerate(selected[j])]
            details[cid] = detail
        return dict(criterion_status=statuses, evidence_reference=evidence, missing_evidence=missing,
                    criterion_rationale=rationales, details=details,
                    neural_belief=dict(probabilities=probabilities, abstention=q, calibration=calibration,
                                       provenance=self.checkpoint_metadata), retrieval_stats=packet['stats'])

    def close(self):
        self.head = None
        self.last = {}
        self.models.close()
