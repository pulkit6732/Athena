"""Official APCTT lifecycle adapter with independent verbatim/contract guards."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

from .decision_decoder import decode, decode_neural, decode_evidence_coupled
from .extractor import extract_document
from .retriever_verifier import NeuralScorer, RetrieverVerifier
from .scope_ledger import ScopeLedger


def _log_peak_memory(diagnostics: dict) -> None:
    """One stderr line with peak RSS (MODULE_GUIDE §7.4: 12 GB available to the worker)."""
    try:
        import resource
        import sys
        peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024  # KiB on Linux
        diagnostics['peak_rss_gib'] = peak_gib
        policy = diagnostics.get('policy') or {}
        head = (policy.get('readiness_head') or {})
        print(f'athena peak RSS {peak_gib:.2f} GiB; assess {diagnostics.get("elapsed_seconds", 0):.1f} s; '
              f'route {policy.get("route")}; head {head.get("head")}; llm {head.get("llm")}; stages {policy.get("stage_seconds")}',
              file=sys.stderr)
    except (ImportError, OSError):
        pass  # resource is POSIX-only; the organizer's worker is Linux


class AssessmentModule:
    def __init__(self):
        self.loaded = False
        self.pages = ()
        self.diagnostics = {}
        self.neural = None
        self.verifier = None

    def load(self, config: dict, asset_root: Path) -> None:
        if self.loaded:
            self.close()
        self.checklist = config['checklist']
        criteria = self.checklist['criteria']
        ids = [c['criterion_id'] for c in criteria]
        if len(set(ids)) != len(ids) or not ids:
            raise ValueError('Checklist requires distinct criterion IDs')
        self.settings = dict(config.get('module', {}).get('settings', {}))
        self.settings.setdefault('neural_device', config.get('compute', {}).get('device', 'cpu'))
        # The worker seeds `random` only (MODULE_GUIDE §2); seed NumPy and PyTorch from the run seed.
        seed = int(config.get('compute', {}).get('seed', 42))
        try:
            import numpy as np
            np.random.seed(seed)
            import torch
            torch.manual_seed(seed)
        except ImportError:
            pass
        self.engine_mode = self.settings.get('engine', 'legacy')
        if self.engine_mode not in ('legacy', 'neural_v1', 'neural_v2', 'athena_v3'):
            raise ValueError('Unknown assessment engine')
        if self.engine_mode == 'athena_v3':
            from .athena_v3 import AthenaV3Engine
            self.verifier = AthenaV3Engine(criteria, self.settings, asset_root)
            self.neural = self.verifier.models
        elif self.engine_mode == 'neural_v2':
            from .neural_v2 import NeuralEvidenceEngine
            self.verifier = NeuralEvidenceEngine(criteria, self.settings, asset_root)
            self.neural = self.verifier.models
        elif self.engine_mode == 'neural_v1':
            from .neural_engine import NeuralEngine
            self.verifier = NeuralEngine(criteria, self.settings, asset_root)
            self.neural = self.verifier.models
        else:
            self.neural = NeuralScorer(self.settings)
            self.verifier = RetrieverVerifier(criteria, self.neural)
        self.loaded = True

    def assess(self, case: dict, context) -> dict:
        if not self.loaded:
            raise RuntimeError('load() must be called before assess()')
        self.reset_case()
        started = perf_counter()
        pages, backends, seen = [], {}, {}
        for document in case['documents']:
            if context is not None and context.remaining_ms() <= 0:
                raise TimeoutError('Assessment budget exhausted')
            extracted, backend = extract_document(document)
            # An exact text duplicate of an earlier document adds no evidence but doubles document-level counts
            # (phase 21: the same PDF twice moved ofr20211103 from TRL 2 to 5); keep the first copy only.
            signature = hash(tuple(p.raw_text for p in extracted))
            if extracted and signature in seen:
                backends[document['document_id']] = f'skipped: same text as {seen[signature]}'
                continue
            seen[signature] = document['document_id']
            pages.extend(extracted)
            backends[document['document_id']] = backend
        self.pages = tuple(pages)
        ledger = None
        if self.engine_mode == 'athena_v3':
            try:
                observed = self.verifier.evaluate(self.pages, case, context)
                action, policy = observed['action'], observed['policy']
            except TimeoutError as exc:
                # Kit guidance (MODULE_GUIDE "return an abstained result yourself before the limit"): a worker stopped at the limit
                # is a failed case (0 in A and B); an abstention keeps 0.25 in A and every not-established criterion in B.
                observed, action, policy = self._budget_abstention(case, str(exc))
            except Exception as exc:  # GPU memory exhausted in a required stage: same reasoning as the time limit
                if type(exc).__name__ != 'OutOfMemoryError' and 'out of memory' not in str(exc).lower():
                    raise
                observed, action, policy = self._budget_abstention(case, f'{type(exc).__name__}: {str(exc)[:200]}')
        elif self.engine_mode == 'neural_v2':
            observed = self.verifier.evaluate(self.pages, case, context)
            action, policy = decode_evidence_coupled(observed)
        elif self.engine_mode == 'neural_v1':
            observed = self.verifier.evaluate(self.pages, case)
            action, policy = decode_neural(observed)
        else:
            ledger = ScopeLedger(case, self.pages)
            observed = self.verifier.evaluate(self.pages, ledger)
            action, policy = decode(observed, self.settings)
        result = dict(schema_version=case['schema_version'],
                      checklist_version=self.checklist['version'], case_id=case['case_id'],
                      assessment_target=dict(case['assessment_target']), error_code=None,
                      **{key: observed[key] for key in ('criterion_status', 'evidence_reference', 'missing_evidence')},
                      **action)
        if observed['criterion_rationale']:
            result['criterion_rationale'] = observed['criterion_rationale']
        self._self_check(result, case)
        self.diagnostics = dict(elapsed_seconds=perf_counter() - started, backends=backends,
                                empty_or_scanned=[dict(document_id=p.document_id, physical_page=p.physical_page)
                                                  for p in self.pages if p.empty_or_scanned],
                                neural=self.neural.diagnostics,
                                neural_batch=dict(device=self.neural.device, score_calls=self.neural.score_calls,
                                                  encoder_forward_calls=self.neural.encoder_forward_calls,
                                                  nli_forward_calls=self.neural.nli_forward_calls,
                                                  pairs=self.neural.pair_count, max_length=256 if self.engine_mode in ('neural_v2','athena_v3') else 192),
                                criteria=observed['details'],
                                policy=policy, engine=self.engine_mode,
                                retrieval_stats=observed.get('retrieval_stats', {}),
                                scope_ledger=ledger.serialize() if ledger is not None else [],
                                software_analogy=dict(functional_exemplar=ledger.software_functional_exemplar,
                                                      sources=ledger.software_analogy_sources) if ledger is not None else {},
                                validated_model=ledger.validated_model if ledger is not None else None)
        _log_peak_memory(self.diagnostics)
        return result

    def _budget_abstention(self, case: dict, reason: str):
        """Contract-valid abstention when the case budget runs out: no criterion is claimed, no evidence is cited."""
        target = case['assessment_target'].get('description', 'the assessed target')
        ids = [c['criterion_id'] for c in self.checklist['criteria']]
        observed = dict(criterion_status={cid: 'insufficient evidence' for cid in ids}, evidence_reference={cid: [] for cid in ids},
                        missing_evidence={cid: f'The assessment of {target} stopped before this criterion could be checked (time or GPU-memory limit).' for cid in ids},
                        criterion_rationale={}, details={}, retrieval_stats={})
        action = dict(assessment_status='abstained', predicted_trl=None, abstention_reason='insufficient evidence')
        return observed, action, dict(source='budget_abstention', route='timeout_fallback', reason=reason)

    def _self_check(self, result: dict, case: dict):
        ids = {c['criterion_id'] for c in self.checklist['criteria']}
        assert set(result['criterion_status']) == set(result['evidence_reference']) == ids
        pages = {(p.document_id, p.physical_page): p.raw_text for p in self.pages}
        counts = {d['document_id']: d['page_count'] for d in case['documents']}
        assert set(result['missing_evidence']) == {cid for cid, status in result['criterion_status'].items()
                                                    if status == 'insufficient evidence'}
        for cid, status in result['criterion_status'].items():
            citations = result['evidence_reference'][cid]
            assert status != 'met' or citations
            if status == 'insufficient evidence':
                assert isinstance(result['missing_evidence'][cid], str) and result['missing_evidence'][cid].strip()
            assert len(citations) <= 3
            seen = set()
            for citation in citations:
                doc, page, quote = citation['document_id'], citation['page'], citation['supporting_span']
                assert isinstance(page, int) and not isinstance(page, bool) and 1 <= page <= counts[doc]
                assert isinstance(quote, str) and 45 <= len(quote) <= 360
                assert quote in pages[(doc, page)]
                assert (doc, page) not in seen
                seen.add((doc, page))
        for key in ('confidence', 'uncertainty', 'trl_rationale', 'criterion_rationale'):
            assert key not in result or result[key] is not None
        assert 'trl_rationale' not in result or result['assessment_status'] == 'completed'
        # The kit's contract package exists in development environments but NOT inside the
        # organizer's worker (the pinned base). The server applies the same validation to every
        # result, so this extra check runs only when available; the asserts above always run.
        try:
            from apctt_contracts.results import validate_result
            from apctt_contracts.config import Checklist
        except ImportError:
            return
        issues = validate_result(result, case=case, checklist=Checklist.model_validate(self.checklist))
        if issues:
            raise ValueError(f'Official result contract rejected output: {[i.as_dict() for i in issues]}')

    def reset_case(self) -> None:
        self.pages = ()
        self.diagnostics = {}

    def close(self) -> None:
        self.reset_case()
        if getattr(self, 'engine_mode', None) in ('neural_v1','neural_v2','athena_v3') and self.verifier is not None:
            self.verifier.close()
        elif self.neural is not None:
            self.neural.close()
        self.loaded = False
