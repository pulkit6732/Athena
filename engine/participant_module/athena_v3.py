"""ATHENA v3: readiness profile + evidence ladder + Component-B/C evidence ranking.

Decision regimes
- The v2 evidence ladder (scope ledger, structural checks, contrastive NLI, trained head) is
  always run. If it finds no in-scope completed evidence it abstains, and v3 keeps that.
- Full technical reports (vocabulary like a real report): the TRL is the expected-Component-A
  maximiser of a document-level readiness-profile classifier trained on the public reports.
- Short or synthetic inputs (outside the classifier's training distribution): the v2 ladder
  decides, unchanged.
Evidence: every criterion is ranked over body pages only (no front matter, contents,
reference lists or publishing boilerplate); up to three distinct pages, strongest verbatim
empirical sentence first.
"""
from __future__ import annotations
import collections
import gc
import json
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import evidence_v3 as ev
from .decision_decoder import decode_evidence_coupled
from .neural_v2 import NeuralEvidenceEngine, canonical_pages, check_deadline
from .llm_probe import LLMProbe, QUESTION_NAMES, build_prompt, summary_region
from .trl_head_v4 import STAGE9_QUESTION, TrlHeadV4
from .evidence_judge import EvidenceJudge, STAGE_LETTERS, STAGE_QUESTION
from .readiness_profile import FEATURE_NAMES, body_text, profile, vector
from .retriever_verifier import criterion_kind

MIN_REPORT_WORDS = 300
RESCUE_MIN_DOMAIN_RELEVANCE = 0.5
FALLBACK_TRL = 6  # most frequent level of the public reports; used only when the readiness profile returns no usable distribution
# Scope check (phase 20, L7): abstain 'out of scope' when the assessment target is not what the documents are about.
# Harness s20 (receipts/phase20/fit_layers_s20.json, scripts/phase20/scope_margins.py): mean of the 5 best target-passage cosines
# was >= 0.523 on all 287 real reports (incl. distractor cases) and 11 not-determinable ones; < 0.50 caught 40/40 far and
# 34/40 near wrong targets. Word coverage made it worse (17/40 near), so it is off (None). SCOPE_MAX_TOP5 = None turns the check off.
SCOPE_MAX_TOP5 = 0.50
SCOPE_MAX_COVERAGE = None


def off_target(stats: dict) -> bool:
    """True when the scope signals are strictly below their thresholds (missing or None signals count as on-target)."""
    if SCOPE_MAX_TOP5 is None:
        return False
    top5, cover = stats.get('domain_top5'), stats.get('target_coverage')
    if top5 is None or top5 >= SCOPE_MAX_TOP5:
        return False
    return SCOPE_MAX_COVERAGE is None or (cover is not None and cover < SCOPE_MAX_COVERAGE)
NLI_TOP = 24
# Evidence judge (reorders the top candidates per level criterion once the TRL is fixed). Measured: 4B nf4 load 6 s warm,
# ~7 prompts/s, 3.9 GiB peak on an 8 GB laptop GPU; the gate leaves room for a slow cold load and stops cleanly near the limit.
JUDGE_K = 8
JUDGE_MIN_REMAINING_MS = 70000
JUDGE_STOP_MS = 20000
# Budget gates (180 s per case, load included). Measured in the pinned base on an 8 GB laptop
# GPU: Qwen3-1.7B cold load 20-25 s, seven probes 5-10 s.
LLM_LOAD_MIN_REMAINING_MS = 80000
LLM_MIN_REMAINING_MS = 30000
# The optional probe stops early (profile-only head) instead of running into the case deadline: on a slow or CPU-only
# machine the seven probes can take longer than the budget, and a raised TimeoutError would fail the whole case.
LLM_STOP_MS = 25000


class ProbeStop(Exception):
    """The optional LLM probe ran out of its share of the budget; the profile-only head decides."""


def probe_deadline(context, stage):
    if context is not None and context.remaining_ms() < LLM_STOP_MS:
        raise ProbeStop(stage)
RANK_NLI_MIN_REMAINING_MS = 25000


def read_asset(path: Path) -> dict:
    """Read a JSON asset; a missing or unreadable file raises ValueError naming it (load_optional turns it into 'unavailable')."""
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'cannot read asset {path.name}: {exc}') from None


def component_a_matrix():
    s = np.zeros((9, 9))
    for p in range(9):
        for t in range(9):
            s[p, t] = 1. if p == t else .5 if abs(p - t) == 1 else 0.
    return s


A_SCORE = component_a_matrix()
CONSENSUS_KINDS = ('level_3', 'requirements', 'environment', 'target')


def consensus_page(statuses: dict, evidence: dict, kinds: dict) -> None:
    """0.5.7: C03/C10/C11/C12 evidence also points to the page the met level criteria (TRL 4 and up) cite first most often.

    That page holds the calibration/validation results these criteria are about (pilot gold: 1 more page hit, 0 lost).
    Only the 3rd item is replaced, so the first quote (Component C) and every status stay unchanged.
    """
    firsts = [evidence[cid][0] for cid, k in kinds.items()
              if k.startswith('level_') and int(k.split('_')[1]) >= 4 and statuses.get(cid) == 'met' and evidence.get(cid)]
    if not firsts:
        return
    counts = collections.Counter((e['document_id'], e['page']) for e in firsts)
    page = counts.most_common(1)[0][0]
    item = next(e for e in firsts if (e['document_id'], e['page']) == page)
    for cid, k in kinds.items():
        cur = evidence.get(cid) or []
        if k in CONSENSUS_KINDS and statuses.get(cid) == 'met' and page not in [(e['document_id'], e['page']) for e in cur[:3]]:
            evidence[cid] = cur[:2] + [dict(item)]
INTERVAL_MASS = 0.8


def confidence_fields(probs, trl):
    """Optional result fields from the model's own TRL distribution (not scored; reported honestly, never inflated).

    confidence = probability of the reported TRL; uncertainty = narrowest TRL interval around it holding >= INTERVAL_MASS of the mass.
    """
    p = np.asarray(probs, dtype=float)
    if not np.all(np.isfinite(p)) or p.sum() <= 0.:  # no usable distribution: report "no information", never an invalid number (the kit would reject the whole result)
        return dict(confidence=0.0, uncertainty=dict(kind='trl_interval', lower=1, upper=9))
    lo = hi = trl
    while p[lo - 1: hi].sum() < INTERVAL_MASS and (lo > 1 or hi < 9):
        left = p[lo - 2] if lo > 1 else -1.
        right = p[hi] if hi < 9 else -1.
        if left >= right:
            lo -= 1
        else:
            hi += 1
    return dict(confidence=round(float(min(1., max(0., p[trl - 1]))), 4), uncertainty=dict(kind='trl_interval', lower=int(lo), upper=int(hi)))


class ProfileClassifier:
    """Two exported heads: 'profile' and 'profile_llm' (profile + LLM yes/no log-odds)."""
    def __init__(self, path: Path):
        d = read_asset(path)
        if d.get('format') != 'athena-profile-v3' or d['feature_names'] != list(FEATURE_NAMES):
            raise ValueError('Readiness-profile asset does not match feature contract')
        if d.get('llm_questions') != list(QUESTION_NAMES):
            raise ValueError('Readiness-profile asset does not match LLM question contract')
        self.heads = d['heads']; self.llm_catalog_id = d['llm_catalog_id']; self.provenance = d['provenance']

    def probabilities(self, x, head='profile') -> np.ndarray:
        h = self.heads[head]
        z = (np.asarray(x, dtype=float) - np.array(h['mean'])) / np.array(h['scale'])
        logits = np.array(h['coef']) @ z + np.array(h['intercept'])
        p = np.exp(logits - logits.max()); p /= p.sum()
        out = np.zeros(9)
        for c, v in zip(h['classes'], p):
            out[c - 1] = v
        return out


class LowReadinessGate:
    """Concept-stage / laboratory-only detector: standardized logistic regression over the Qwen3-4B answer to one stage question (team-trained asset).

    The readiness profile was trained on TRL 4-9 reports only and cannot answer below TRL 4. The gate fires only at a very high
    probability (threshold 0.95: 0 false alarms in 147 leave-one-out TRL>=4 reports, 0/18 on a held-out batch) and then answers a fixed low TRL.
    """
    def __init__(self, path: Path, llm_catalog_id: str):
        d = read_asset(path)
        if d.get('format') != 'athena-lowgate-v2' or d['stage_letters'] != list(STAGE_LETTERS) or d['question'] != STAGE_QUESTION:
            raise ValueError('Low-readiness gate asset does not match the stage-question contract')
        if d['llm_catalog_id'] != llm_catalog_id:
            raise ValueError('low_gate asset was fitted on a different LLM than evidence_judge')
        self.mean, self.scale = np.array(d['mean']), np.array(d['scale'])
        self.coef, self.intercept = np.array(d['coef']), float(d['intercept'])
        self.threshold, self.override_trl, self.provenance = float(d['threshold']), int(d['override_trl']), d['provenance']
        if not (0. < self.threshold < 1. and 1 <= self.override_trl <= 3 and len(self.coef) == len(STAGE_LETTERS)):
            raise ValueError('Low-readiness gate asset has an invalid threshold, override level or weight vector')

    def probability(self, log_probs: dict) -> float:
        z = (np.array([log_probs[x] for x in STAGE_LETTERS], dtype=float) - self.mean) / self.scale
        score = float(self.coef @ z + self.intercept)
        if not np.isfinite(score):  # a non-finite model output must never fire the gate
            return 0.
        return float(1. / (1. + np.exp(-score)))


class LayerHead:
    """Layer head (team-trained asset, phase 20 L4a): one hidden layer of the readiness probe LLM on the summary region with the
    nine-option stage question -> standardize -> PCA -> multinomial LR -> P(TRL 1..9). Feeds the stage head v2; never decides alone."""
    def __init__(self, path: Path, probe_catalog_id: str):
        d = read_asset(path)
        if d.get('format') != 'athena-layerhead-v1' or d['catalog_id'] != probe_catalog_id:
            raise ValueError('layer-head asset does not match the format or the llm_probe model')
        self.layer, self.pool, self.question = int(d['layer']), d['pool'], d['question']
        self.mean, self.scale = np.array(d['mean']), np.array(d['scale'])
        self.pca_mean, self.components = np.array(d['pca_mean']), np.array(d['pca_components'])
        self.coef, self.intercept, self.classes = np.array(d['coef']), np.array(d['intercept']), [int(c) for c in d['classes']]
        # PCA mean is per input dimension; components are (n_components, input dimension); LR works on the n_components scores.
        if not (self.pool in ('mean', 'last') and self.scale.shape == self.mean.shape == self.pca_mean.shape
                and self.components.ndim == 2 and self.components.shape[1] == len(self.mean)
                and self.coef.shape == (len(self.classes), self.components.shape[0]) and all(1 <= c <= 9 for c in self.classes)):
            raise ValueError('layer-head asset has an invalid shape, pool or class')
        self.provenance = d['provenance']

    def probabilities(self, state) -> np.ndarray | None:
        """P(TRL 1..9), or None for a wrong-sized or non-finite input (the stage head then does not override)."""
        state = np.asarray(state, dtype=float)
        if state.shape != self.mean.shape:
            return None
        with np.errstate(all='ignore'):
            logits = self.coef @ (((state - self.mean) / self.scale - self.pca_mean) @ self.components.T) + self.intercept
        if not np.all(np.isfinite(logits)):
            return None
        p = np.exp(logits - logits.max()); p /= p.sum()
        out = np.zeros(9)
        for c, v in zip(self.classes, p):
            out[c - 1] = v
        return out


LAYER_EPS = 1e-4  # stage head v2 inputs are log(p + 1e-4) of the layer head (scripts/phase20/export_stage_head.py)


class StageHead:
    """TRL head trained on every labelled real report, low-readiness ones included (team-trained asset, phase 18).

    Inputs: the 32 readiness-profile features, the seven Qwen3-1.7B probe answers and the Qwen3-4B answer to the stage question.
    It only overrides the readiness-profile TRL when it puts more than override_mass of its probability on TRL <= max_override_trl,
    because the profile head is the stronger model for TRL 6 and above.
    """
    def __init__(self, path: Path, llm_catalog_id: str, probe_catalog_id: str):
        d = read_asset(path)
        self.uses_layer = d.get('format') == 'athena-stagehead-v2'  # v2: + log(p + 1e-4) of the nine layer-head probabilities
        names = (list(FEATURE_NAMES) + list(QUESTION_NAMES) + [f'stage_{x}' for x in STAGE_LETTERS]
                 + ([f'layer_p{t}' for t in range(1, 10)] if self.uses_layer else []))
        if d.get('format') not in ('athena-stagehead-v1', 'athena-stagehead-v2') or d['feature_names'] != names or d['stage_question'] != STAGE_QUESTION:
            raise ValueError('Stage-head asset does not match the feature / stage-question contract')
        if d['llm_catalog_id'] != llm_catalog_id or d['probe_catalog_id'] != probe_catalog_id:
            raise ValueError('stage_head asset was fitted on different LLMs than evidence_judge / llm_probe')
        self.mean, self.scale = np.array(d['mean']), np.array(d['scale'])
        self.coef, self.intercept, self.classes = np.array(d['coef']), np.array(d['intercept']), [int(c) for c in d['classes']]
        self.override_mass, self.max_override_trl, self.provenance = float(d['override_mass']), int(d['max_override_trl']), d['provenance']
        # Optional up-move (phase 20, TRL 8-9): P(TRL >= 8) > up_mass moves the TRL UP to the head's expected-A choice. Absent = never up.
        self.up_mass = float(d['up_mass']) if d.get('up_mass') is not None else None
        if self.up_mass is not None and not 0. < self.up_mass < 1.:
            raise ValueError('Stage-head asset has an invalid up_mass')
        if not (0. < self.override_mass < 1. and 1 <= self.max_override_trl <= 5 and self.coef.shape == (len(self.classes), len(names))
                and all(1 <= c <= 9 for c in self.classes)):
            raise ValueError('Stage-head asset has an invalid threshold, level or weight shape')

    def probabilities(self, prof, probe_answers: dict, stage_log_probs: dict, layer_probs=None) -> np.ndarray:
        x = vector(prof) + [float(probe_answers[q]) for q in QUESTION_NAMES] + [float(stage_log_probs[k]) for k in STAGE_LETTERS]
        if self.uses_layer:
            if layer_probs is None:  # layer head missing or failed: all-zero output, so the profile TRL stands
                return np.zeros(9)
            x += [float(np.log(v + LAYER_EPS)) for v in layer_probs]
        with np.errstate(all='ignore'):  # non-finite inputs are handled just below, without warnings on stderr
            logits = self.coef @ ((np.asarray(x, dtype=float) - self.mean) / self.scale) + self.intercept
        out = np.zeros(9)
        if not np.all(np.isfinite(logits)):  # a non-finite model output must never override the profile TRL
            return out
        p = np.exp(logits - logits.max()); p /= p.sum()
        for c, v in zip(self.classes, p):
            out[c - 1] = v
        return out

    def decide(self, probs: np.ndarray):
        """(override?, TRL by expected Component A, low mass)."""
        mass = float(probs[:self.max_override_trl].sum())
        return mass > self.override_mass, int((A_SCORE @ probs).argmax()) + 1, mass

    def moves_up(self, probs: np.ndarray, new_trl: int, current_trl: int) -> bool:
        """True when the up-move is configured, P(TRL >= 8) exceeds up_mass and the head's choice is above the current TRL."""
        return self.up_mass is not None and float(probs[7:].sum()) > self.up_mass and new_trl > current_trl


def load_optional(factory, path):
    """Optional team assets (stage head, low gate): an unreadable or mismatched file disables that component instead of failing load()."""
    try:
        return factory(path), 'loaded'
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:  # JSON decode = ValueError, missing key = KeyError, non-object JSON = AttributeError
        return None, f'unavailable ({type(exc).__name__}: {str(exc)[:160]})'


class AthenaV3Engine:
    def __init__(self, criteria, settings, asset_root):
        self.criteria = criteria
        self.settings = settings
        self.v2 = NeuralEvidenceEngine(criteria, settings, asset_root)
        self.models = self.v2.models
        root = Path(asset_root).resolve()
        path = (root / settings.get('readiness_profile', 'athena_profile_v3.json')).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Profile asset must be inside asset_root')
        self.profile = ProfileClassifier(path)
        self.kinds = [criterion_kind(c['description']) for c in criteria]
        self.context = None
        self.cands = {}
        self.judge = None; self.judge_id = settings.get('evidence_judge')
        self.gate = None; self.gate_status = 'not configured'
        if settings.get('low_gate'):
            if not self.judge_id:
                raise ValueError('low_gate needs the evidence_judge model')
            gate_path = (root / settings['low_gate']).resolve()
            if not gate_path.is_relative_to(root):
                raise ValueError('Low-readiness gate asset must be inside asset_root')
            self.gate, self.gate_status = load_optional(lambda p: LowReadinessGate(p, self.judge_id), gate_path)
        self.stage = None; self.stage_status = 'not configured'
        if settings.get('stage_head'):
            if not (self.judge_id and settings.get('llm_probe')):
                raise ValueError('stage_head needs the evidence_judge and llm_probe models')
            stage_path = (root / settings['stage_head']).resolve()
            if not stage_path.is_relative_to(root):
                raise ValueError('Stage-head asset must be inside asset_root')
            self.stage, self.stage_status = load_optional(lambda p: StageHead(p, self.judge_id, settings['llm_probe']), stage_path)
        self.layer = None; self.layer_status = 'not configured'
        if settings.get('layer_head'):
            if not settings.get('llm_probe'):
                raise ValueError('layer_head needs the llm_probe model')
            layer_path = (root / settings['layer_head']).resolve()
            if not layer_path.is_relative_to(root):
                raise ValueError('Layer-head asset must be inside asset_root')
            self.layer, self.layer_status = load_optional(lambda p: LayerHead(p, settings['llm_probe']), layer_path)
        # Phase 23: TRL head v4 decides the TRL on every in-scope input (short documents included); see trl_head_v4.py.
        self.v4 = None; self.v4_status = 'not configured'
        if settings.get('trl_head_v4'):
            if not self.judge_id:
                raise ValueError('trl_head_v4 needs the evidence_judge model')
            v4_path = (root / settings['trl_head_v4']).resolve()
            if not v4_path.is_relative_to(root):
                raise ValueError('TRL head v4 asset must be inside asset_root')
            self.v4, self.v4_status = load_optional(lambda p: TrlHeadV4(p, self.judge_id), v4_path)
        self.llm = None; self.llm_status = 'disabled by settings'
        self.llm_wanted = settings.get('llm_probe')
        if self.llm_wanted:
            if self.llm_wanted != self.profile.llm_catalog_id:
                raise ValueError('llm_probe setting does not match the trained readiness head')
            # Loaded lazily inside assess() and only when the case budget allows (see _llm()).
            self.llm_status = 'deferred'

    def _llm(self, context):
        """Load the LLM probe on first use, only with enough remaining budget. Never raises."""
        if self.llm is not None or not self.llm_wanted:
            return self.llm
        if self.llm_status.startswith('unavailable'):
            return None
        if not torch.cuda.is_available():  # measured: one 1.7B forward on a laptop CPU can take a minute, enough to overrun the case limit
            self.llm_status = 'skipped: no CUDA device; profile-only head'
            return None
        if context is not None and context.remaining_ms() < LLM_LOAD_MIN_REMAINING_MS:
            self.llm_status = 'skipped before load: insufficient remaining time budget; profile-only head'
            return None
        try:
            started = time.perf_counter()
            self.llm = LLMProbe(self.llm_wanted, self.models.device if self.models.device != 'cpu' else 'cpu')
            self.llm_status = f'loaded offline {self.llm_wanted} in {time.perf_counter() - started:.1f} s'
        except Exception as exc:  # any load failure (corrupt weights raise library-specific errors, not only OSError/RuntimeError)
            # Recorded, not silent: the profile-only head is used and diagnostics say why.
            self.llm = None; self.llm_status = f'unavailable ({type(exc).__name__}); profile-only head'
            if torch.cuda.is_available():
                gc.collect(); torch.cuda.empty_cache()  # release partial loads before the next stage
        return self.llm

    # ---------- neural helpers (shared frozen catalogue models) ----------
    @torch.inference_mode()
    def _embed(self, texts, max_length=160):
        tok, model = self.models.encoder
        out = []
        for start in range(0, len(texts), 256):
            check_deadline(self.context, 'evidence embedding')
            e = tok(texts[start:start + 256], padding=True, truncation=True, max_length=max_length, return_tensors='pt').to(self.models.device)
            h = model(**e).last_hidden_state; m = e['attention_mask'].unsqueeze(-1)
            out.append(F.normalize(((h * m).sum(1) / m.sum(1).clamp_min(1)).float(), dim=-1).cpu())
            self.models.encoder_forward_calls += 1
        return torch.cat(out) if out else torch.zeros(0, 384)

    @torch.inference_mode()
    def _nli(self, premises, hypotheses):
        if not premises:
            return np.zeros(0)
        tok, model = self.models.nli
        label = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}['entailment']
        pairs = list(dict.fromkeys(zip(premises, hypotheses))); pos = {v: i for i, v in enumerate(pairs)}
        probs = []
        for start in range(0, len(pairs), 128):
            check_deadline(self.context, 'evidence NLI')
            chunk = pairs[start:start + 128]
            e = tok([p for p, _ in chunk], [h for _, h in chunk], padding=True, truncation='only_first', max_length=256, return_tensors='pt').to(self.models.device)
            probs.append(model(**e).logits.float().softmax(-1)[:, label].cpu())
            self.models.nli_forward_calls += 1
        flat = torch.cat(probs).numpy()
        return np.array([flat[pos[pair]] for pair in zip(premises, hypotheses)])

    # ---------- evidence ranking ----------
    def rank(self, pages, case):
        canon = canonical_pages(pages)
        totals = {}
        for p in canon:
            totals[p.document_id] = max(totals.get(p.document_id, 0), p.physical_page)
        pclass = {(p.document_id, p.physical_page): ev.page_class(p.raw_text, p.physical_page, totals[p.document_id]) for p in canon}
        target = case['assessment_target']['description']
        tw = ev.target_words(target)
        ledger = self.v2.ledger
        spans, seen = [], set()
        for p in canon:
            if pclass[(p.document_id, p.physical_page)] not in ('body',):
                continue
            for s in p.spans:
                a, b = ev.trim_heading(p.raw_text, s.start_char, s.end_char)
                if (a, b) != (s.start_char, s.end_char) and 45 <= b - a <= 360:
                    s = replace(s, start_char=a, raw_slice=p.raw_text[a:b], model_text=' '.join(p.raw_text[a:b].split()).lower())
                if s.model_text in seen:
                    continue
                seen.add(s.model_text)
                q = ev.span_quality(s.raw_slice, tw)
                if ledger is not None and ledger.foreign_target(s.raw_slice):
                    q = 0.
                spans.append((s, q))
        ranked = {}
        if not spans:
            return {c['criterion_id']: [] for c in self.criteria}, dict(spans=0)
        texts = [s.model_text for s, _ in spans]
        overlap = np.array([len(tw & set(re.findall(r'[a-z][a-z\-]{2,}', t))) for t in texts], dtype=float)
        cached = getattr(self.v2, 'span_vectors', {}) or {}
        missing = [t for t in dict.fromkeys(texts) if t not in cached]
        fresh = dict(zip(missing, self._embed(missing, max_length=256))) if missing else {}
        E = torch.stack([cached[t] if t in cached else fresh[t] for t in texts])
        premises, hyps, owners = [], [], []
        prelim = {}
        qualities = {}
        for j, (c, kind) in enumerate(zip(self.criteria, self.kinds)):
            quality = np.array([ev.kind_quality(kind, s.raw_slice, q) for s, q in spans])
            if kind == 'target':
                quality = np.where(quality > 0, np.minimum(1., quality + .15 * np.minimum(overlap, 2)), 0.)
            qualities[j] = quality
            hyp = ev.HYPOTHESES.get(kind) or c['description']
            exemplars = ev.EXEMPLARS.get(kind, []) + [f'{target}. {hyp}', c['description']]
            X = self._embed(exemplars)
            sim = (E @ X.T).max(1).values.numpy()
            cue = np.array([bool(ev._CUES[kind].search(t)) for t in texts], dtype=float) if kind in ev._CUES else np.zeros(len(texts))
            base = sim + .5 * cue + 1. * quality
            base[quality <= 0] -= 10
            prelim[j] = base
            for i in np.argsort(-base)[:NLI_TOP]:
                premises.append(texts[i]); hyps.append(hyp); owners.append((j, int(i)))
        nli_skipped = self.context is not None and self.context.remaining_ms() < RANK_NLI_MIN_REMAINING_MS
        # Graceful degradation near the deadline: rank by similarity/cues/quality without NLI.
        probs = np.zeros(len(premises)) if nli_skipped else self._nli(premises, hyps)
        nli = {j: {} for j in prelim}
        for (j, i), p in zip(owners, probs):
            nli[j][i] = float(p)
        for j, c in enumerate(self.criteria):
            score = prelim[j].copy()
            for i, p in nli[j].items():
                score[i] += p
            order = [i for i in np.argsort(-score) if i in nli[j]] + [i for i in np.argsort(-score) if i not in nli[j]]
            self.cands[c['criterion_id']] = [dict(span=spans[i][0], score=float(score[i]), nli=nli[j].get(i, 0.), quality=float(qualities[j][i]))
                                             for i in [k for k in order if qualities[j][k] > 0][:JUDGE_K]]
            picked, pages_seen = [], set()
            for i in order:
                s, q = spans[i][0], qualities[j][i]
                loc = (s.document_id, s.physical_page)
                if q <= 0 or loc in pages_seen:
                    continue
                pages_seen.add(loc)
                picked.append(dict(span=s, score=float(score[i]), nli=nli[j].get(i, 0.), quality=float(q)))
                if len(picked) == 3:
                    break
            ranked[c['criterion_id']] = picked
        return ranked, dict(spans=len(spans), nli_pairs=0 if nli_skipped else len(premises), nli_skipped=nli_skipped,
                            embedded_new=len(missing), reused=len(texts) - len(missing))

    # ---------- shared 4B model: low-readiness gate and evidence judge ----------
    def _load_judge(self):
        if self.judge is None and not torch.cuda.is_available():  # the 4-bit (nf4) judge needs CUDA; fail fast instead of spending seconds on a load that cannot work
            raise RuntimeError('evidence judge needs a CUDA device (nf4)')
        if self.llm is not None:  # free the readiness probe first: both models together would not fit the 7 GiB budget
            self.llm.close(); self.llm = None; self.llm_status = 'deferred'
        if self.judge is None:
            self.judge = EvidenceJudge(self.judge_id)

    def _low_gate(self, pages, case, trl, context, prof=None, head_info=None):
        """Return (TRL, gate probability or None, info).

        With a stage head and the seven probe answers, the stage head may move the TRL down to 2-5 (see StageHead).
        Otherwise the low-readiness gate overrides only for a very confident concept-stage / lab-only report.
        Never raises: any failure (model load, CUDA OOM, time) keeps the readiness-profile TRL and is recorded.
        """
        answers7 = (head_info or {}).get('answers')
        use_stage = self.stage is not None and prof is not None and answers7 is not None
        info = dict(enabled=self.gate is not None or use_stage, fired=False, source='stage_head' if use_stage else 'low_gate',
                    asset_status=dict(stage_head=getattr(self, 'stage_status', None), low_gate=getattr(self, 'gate_status', None)))
        if self.gate is None and not use_stage:
            return trl, None, info
        if context is not None and context.remaining_ms() < JUDGE_MIN_REMAINING_MS:
            return trl, None, dict(info, skipped='insufficient remaining time budget')
        started = time.perf_counter()
        try:
            self._load_judge()
            raw = [p.raw_text for p in pages]
            classes = [ev.page_class(t, i + 1, len(raw)) for i, t in enumerate(raw)]
            answers = self.judge.stage_log_probs(case, summary_region(raw, classes))
            if use_stage:
                sp = self.stage.probabilities(prof, answers7, answers, (head_info or {}).get('layer_probs'))
                override, new_trl, mass = self.stage.decide(sp)
                up = self.stage.moves_up(sp, new_trl, trl)
                info.update(low_mass=round(mass, 4), high_mass=round(float(sp[7:].sum()), 4), stage_trl=new_trl,
                            stage_probabilities=[round(float(v), 4) for v in sp],
                            stage_log_probs={k: round(v, 2) for k, v in answers.items()}, seconds=round(time.perf_counter() - started, 1))
                if (override or up) and new_trl != trl:
                    return new_trl, mass, dict(info, fired=True, profile_trl=trl, direction='up' if up and not override else 'down')
                return trl, mass, info
            if self.gate is None:
                return trl, None, info
            g = self.gate.probability(answers)
            info.update(probability=round(g, 4), stage_log_probs={k: round(v, 2) for k, v in answers.items()}, seconds=round(time.perf_counter() - started, 1))
            if g > self.gate.threshold:
                return self.gate.override_trl, g, dict(info, fired=True, profile_trl=trl)
            return trl, g, info
        except Exception as exc:  # includes CUDA OOM and corrupt weights; the gate is optional, so the profile TRL stands and the failure is recorded
            if torch.cuda.is_available():
                gc.collect(); torch.cuda.empty_cache()  # release partial loads before the next stage
            return trl, None, dict(info, failed=type(exc).__name__, seconds=round(time.perf_counter() - started, 1))

    @torch.inference_mode()
    def _v4_decision(self, pages, case, engine_vec):
        """(TRL, probabilities, info) from TRL head v4 over all pages; (None, None, info) on any failure. Never raises."""
        started = time.perf_counter()
        try:
            self._load_judge()
            raw = [p.raw_text for p in pages]
            region = summary_region(raw, [ev.page_class(t, i + 1, len(raw)) for i, t in enumerate(raw)])
            probe = self.judge.probe
            digits = [probe.tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(1, 10)]
            ids = probe.tokenizer(build_prompt(probe.tokenizer, case, region, STAGE9_QUESTION), return_tensors='pt').to(probe.device)
            mc9 = torch.log_softmax(probe.model(**ids).logits[0, -1].float()[digits], -1).cpu().numpy()
            probs = self.v4.probabilities(region, mc9, engine_vec)
            info = dict(used=True, engine_inputs='missing (short or abstained route)' if engine_vec[-1] else 'readiness route',
                        stage9_log_probs=[round(float(v), 3) for v in mc9], probabilities=[round(float(v), 4) for v in probs],
                        seconds=round(time.perf_counter() - started, 1), provenance=self.v4.provenance)
            if probs.sum() <= 0.:
                return None, None, dict(info, used=False, failed='non-finite head output')
            return self.v4.decide(probs), probs, info
        except Exception as exc:  # includes CUDA OOM; the shipped decision stands and the failure is recorded
            if torch.cuda.is_available():
                gc.collect(); torch.cuda.empty_cache()
            return None, None, dict(used=False, failed=type(exc).__name__, seconds=round(time.perf_counter() - started, 1))

    def _v4_in_scope(self, stats) -> bool:
        """Phase 23 scope fix: a low passage match alone is not 'out of scope' when most target words occur in the documents."""
        cov = stats.get('target_coverage')
        return self.v4 is not None and cov is not None and cov >= self.v4.scope_min_coverage

    # ---------- evidence judge ----------
    def _judge_rerank(self, ranked, case, trl, context):
        """Reorder the top candidates of each level criterion that will be reported as met. Never raises, never changes the TRL."""
        info = dict(enabled=bool(self.judge_id), judged_criteria=0, changed_first=0)
        if not self.judge_id:
            return ranked, info
        if context is not None and context.remaining_ms() < JUDGE_MIN_REMAINING_MS:
            return ranked, dict(info, skipped='insufficient remaining time budget')
        started = time.perf_counter()
        try:
            self._load_judge()
            info['load_seconds'] = round(time.perf_counter() - started, 1)
            target = case['assessment_target']['description']
            out = dict(ranked)
            for c, kind in zip(self.criteria, self.kinds):
                cid = c['criterion_id']
                if not kind.startswith('level_') or int(kind.split('_')[1]) > trl:
                    continue
                cands = self.cands.get(cid) or []
                if len(cands) < 2:
                    continue
                criterion = ev.HYPOTHESES[kind].replace('The passage reports', 'The report shows')
                js = self.judge.support(target, criterion, [p['span'].raw_slice for p in cands], context, JUDGE_STOP_MS)
                if any(v is None for v in js):  # out of time: keep the earlier ranking for this and the remaining criteria
                    info['stopped'] = 'time limit'
                    break
                order = sorted(range(len(cands)), key=lambda k: -(cands[k]['nli'] + js[k]))
                if self.settings.get('evidence_judge_mode', 'first') == 'first':
                    order = order[:1]  # the judge only chooses the first item (judged alone for component C); items 2-3 keep the earlier, more diverse pages (component B)
                picked, seen = [], set()
                for k in order:
                    loc = (cands[k]['span'].document_id, cands[k]['span'].physical_page)
                    if loc not in seen:
                        seen.add(loc); picked.append(dict(cands[k], judge=js[k]))
                    if len(picked) == 3:
                        break
                for p in ranked[cid]:  # top up with the earlier picks if the judged candidates cover fewer than three pages
                    loc = (p['span'].document_id, p['span'].physical_page)
                    if len(picked) < 3 and loc not in seen:
                        seen.add(loc); picked.append(p)
                info['judged_criteria'] += 1
                info['changed_first'] += int(bool(ranked[cid]) and picked[0]['span'] is not ranked[cid][0]['span'])
                out[cid] = picked
            info['seconds'] = round(time.perf_counter() - started, 1)
            return out, info
        except Exception as exc:  # includes CUDA OOM and corrupt weights (library-specific errors); the evidence judge is optional, so recorded and never fatal
            if torch.cuda.is_available():
                gc.collect(); torch.cuda.empty_cache()  # release partial loads before the next stage
            return ranked, dict(info, failed=type(exc).__name__, seconds=round(time.perf_counter() - started, 1))

    # ---------- decision ----------
    def _profile_decision(self, pages, case, context):
        raw = [p.raw_text for p in pages]
        prof = profile(raw, case)
        x = vector(prof); head = 'profile'; answers = None; layer_probs, layer_note = None, 'no probe answers'
        llm = self._llm(context); note = self.llm_status
        if llm is not None:
            if context is not None and context.remaining_ms() < LLM_MIN_REMAINING_MS:
                note = 'skipped: insufficient remaining time budget; profile-only head'
            else:
                classes = [ev.page_class(t, i + 1, len(raw)) for i, t in enumerate(raw)]
                region = summary_region(raw, classes)
                try:
                    answers = self.llm.answer(case, region, deadline=lambda stage: probe_deadline(context, stage))
                except ProbeStop:
                    answers = None; note = 'probe stopped: insufficient remaining time budget; profile-only head'
                except TimeoutError:
                    raise
                except Exception as exc:  # includes torch.cuda.OutOfMemoryError (TimeoutError was re-raised above)
                    # Recorded, not silent: a probe failure must not fail the whole case.
                    answers = None; note = f'probe failed ({type(exc).__name__}); profile-only head'
                    if torch.cuda.is_available():
                        gc.collect(); torch.cuda.empty_cache()  # release partial loads before the next stage
                if answers is not None:
                    x = x + [answers[q] for q in QUESTION_NAMES]; head = 'profile_llm'; note = f'used {self.llm.catalog_id}'
                    layer_probs, layer_note = self._layer_probs(case, region, context)
        probs = self.profile.probabilities(x, head)
        expected = A_SCORE @ probs
        trl = int(expected.argmax()) + 1
        info = dict(head=head, llm=note, answers=answers)
        if self.layer is not None:
            info.update(layer_probs=layer_probs, layer=layer_note)
        return trl, probs, expected, prof, info

    def _layer_probs(self, case, region, context):
        """(layer-head probabilities as a list, note). Never raises: any failure leaves the stage head without override."""
        if self.layer is None:
            return None, self.layer_status
        if context is not None and context.remaining_ms() < LLM_MIN_REMAINING_MS:
            return None, 'skipped: insufficient remaining time budget'
        try:
            p = self.layer.probabilities(self.llm.layer_state(case, region, self.layer.question, self.layer.layer, self.layer.pool))
        except Exception as exc:  # includes CUDA OOM; recorded, not silent
            if torch.cuda.is_available():
                gc.collect(); torch.cuda.empty_cache()
            return None, f'failed ({type(exc).__name__})'
        return (None, 'non-finite or wrong-sized layer state') if p is None else ([round(float(v), 6) for v in p], 'used')

    def _out_of_scope(self, ladder, regime, distinct, stage):
        """Abstain 'out of scope' with nothing claimed: no criterion is 'met' for a target the documents do not discuss."""
        rs = ladder['retrieval_stats']
        statuses = {c['criterion_id']: 'insufficient evidence' for c in self.criteria}
        # The kit allows trl_rationale only on completed results, so the explanation goes into each missing_evidence entry.
        why = (f"The documents do not discuss the assessment target (best passages match it at {rs.get('domain_top5', 0.):.2f}; "
               f"{rs.get('target_coverage', 0.):.0%} of its content words occur in them), so no evidence can be attributed to it.")
        missing = {c['criterion_id']: why for c in self.criteria}
        action = dict(assessment_status='abstained', predicted_trl=None, abstention_reason='out of scope')
        ladder.update(criterion_status=statuses, evidence_reference={k: [] for k in statuses}, missing_evidence=missing, criterion_rationale={},
                      action=action, policy=dict(regime=regime, route='scope_check', distinct_words=distinct, stage_seconds=stage,
                                                 scope={k: rs.get(k) for k in ('domain_relevance', 'domain_top5', 'target_coverage')}))
        return ladder

    def evaluate(self, pages, case, context=None):
        self.context = context
        # Per-case state: rank() refills the judge's candidates only when it runs, so a stale entry from the previous case in the same
        # process pointed at that case's pages (phase 21: KeyError ('D1', 21) on fs20253003 after cir1561).
        self.cands = {}
        stage = {}; t0 = time.perf_counter()
        ladder = self.v2.evaluate(pages, case, context)
        ladder_action, ladder_policy = decode_evidence_coupled(ladder)
        stage['ladder'] = time.perf_counter() - t0
        scoped_pages = tuple(p for p in pages if self.v2.ledger.document_relevance[p.document_id]['eligible'])
        text = body_text([p.raw_text for p in scoped_pages])
        distinct = len(set(re.findall(r'[a-z]{3,}', text)))
        in_distribution = distinct >= MIN_REPORT_WORDS
        regime = 'report' if in_distribution else 'short_or_synthetic'
        # On a full report that is clearly about the target, "insufficient evidence" from the ladder means its rules recognised nothing,
        # not that nothing was done (phase 18: 2 of 107 labelled real reports, both with a determinable TRL); the report heads decide instead.
        # Out-of-scope and conflicting-evidence abstentions, and every short or synthetic input, still abstain.
        # v4_forced: the shipped engine would not reach the readiness route here (false out-of-scope, short input or ladder
        # abstention); with TRL head v4 the case still goes through the report path, with the readiness inputs marked missing
        # exactly as in v4's training data. If v4 then fails, the shipped answer is returned unchanged (shipped_result).
        v4_forced, shipped_result = None, None
        if off_target(ladder['retrieval_stats']):
            if not self._v4_in_scope(ladder['retrieval_stats']):
                return self._out_of_scope(ladder, regime, distinct, stage)
            v4_forced = 'scope_fix'
            shipped_result = lambda: self._out_of_scope(ladder, regime, distinct, stage)  # noqa: E731
        rescued = (ladder_action['assessment_status'] == 'abstained' and in_distribution
                   and ladder_action.get('abstention_reason') == 'insufficient evidence'
                   and ladder['retrieval_stats'].get('domain_relevance', 0.) >= RESCUE_MIN_DOMAIN_RELEVANCE)
        if (ladder_action['assessment_status'] == 'abstained' and not rescued) or not in_distribution:
            reason = 'ladder_abstained' if ladder_action['assessment_status'] == 'abstained' else 'outside_profile_distribution'

            def shipped_ladder(reason=reason):
                ladder.update(action=ladder_action, policy=dict(ladder_policy, regime=regime, route=reason, distinct_words=distinct,
                                                                stage_seconds=stage))
                return ladder
            if self.v4 is None:
                return shipped_ladder()
            v4_forced = v4_forced or reason
            shipped_result = shipped_result or shipped_ladder
        if v4_forced and not scoped_pages:
            scoped_pages = tuple(pages)
        # Evidence ranking first: it does not depend on the TRL, and B/C need it on every case.
        check_deadline(context, 'evidence ranking')
        t = time.perf_counter(); ranked, rstats = self.rank(scoped_pages, case); stage['rank'] = time.perf_counter() - t
        check_deadline(context, 'readiness profile')
        t = time.perf_counter(); trl, probs, expected, prof, head_info = self._profile_decision(scoped_pages, case, context)
        stage['readiness'] = time.perf_counter() - t
        if not np.all(np.isfinite(probs)) or probs.sum() <= 0.:  # argmax of NaN would silently answer TRL 1
            trl = ladder_action.get('predicted_trl') or ladder['neural_belief'].get('peak') or FALLBACK_TRL
            head_info = dict(head_info, fallback=f'non-finite readiness profile; TRL {trl} from the evidence ladder or the public-set mode')
        t = time.perf_counter(); profile_trl = trl; trl, gate_p, gate_info = self._low_gate(scoped_pages, case, trl, context, prof, head_info); stage['low_gate'] = time.perf_counter() - t
        v4_info, v4_probs, shipped_trl = None, None, trl
        if self.v4 is not None:
            t = time.perf_counter()
            evec = TrlHeadV4.engine_vector(None if v4_forced else vector(prof), None if v4_forced else (head_info or {}).get('answers'),
                                           None if v4_forced else gate_info.get('stage_log_probs'))
            v4_trl, v4_probs, v4_info = self._v4_decision(pages, case, evec)
            stage['v4'] = time.perf_counter() - t
            if v4_trl is None:
                if v4_forced:
                    return shipped_result()
            else:
                trl = v4_trl
        t = time.perf_counter(); ranked, judge_info = self._judge_rerank(ranked, case, trl, context); stage['judge'] = time.perf_counter() - t
        page_text ={(p.document_id, p.physical_page): p.raw_text for p in pages}
        statuses, evidence, missing, rationale, details = {}, {}, {}, {}, {}
        for c, kind in zip(self.criteria, self.kinds):
            cid = c['criterion_id']; picks = ranked[cid]
            best_nli = max((p['nli'] for p in picks), default=0.)
            met = False
            if picks:
                if kind.startswith('level_'):
                    k = int(kind.split('_')[1])
                    if k <= trl:
                        # C04 above TRL 4 needs a specific controlled-test analogy (D81), not any calibration line.
                        met = k != 4 or trl == 4 or any(p['nli'] >= .5 and ev.LEVEL4_SPECIFIC.search(p['span'].raw_slice) for p in picks)
                elif kind == 'requirements':
                    met = any(p['nli'] >= .5 and p['quality'] > 0 for p in picks)
                elif kind in ('environment', 'target'):
                    met = True
                else:
                    met = best_nli >= .6
            refuted = ladder['criterion_status'].get(cid) == 'not met'
            statuses[cid] = 'met' if met else 'not met' if refuted else 'insufficient evidence'
            evidence[cid] = [dict(document_id=p['span'].document_id, page=p['span'].physical_page, supporting_span=p['span'].raw_slice)
                             for p in picks] if met else []
            if met:
                rationale[cid] = ('Ranked verbatim passages from body pages (front matter, contents and references excluded); '
                                  'first item is the strongest empirical sentence for this criterion.')
            elif not refuted:
                missing[cid] = (f"For {case['assessment_target']['description']}, the report does not establish: {c['description']}"
                                if not kind.startswith('level_') or int(kind.split('_')[1]) > trl else
                                f"No sufficiently specific in-scope passage was found for: {c['description']}")
            else:
                rationale[cid] = 'Explicit in-scope failure/negation supported by contrastive refutation NLI.'
            details[cid] = dict(kind=kind, selected=[p['span'].serialize(page_text[(p['span'].document_id, p['span'].physical_page)]) for p in picks if met],
                                candidates=[dict(document_id=p['span'].document_id, page=p['span'].physical_page, score=p['score'], nli=p['nli'], quality=p['quality']) for p in picks],
                                ladder_status=ladder['criterion_status'].get(cid))
        consensus_page(statuses, evidence, dict(zip((c['criterion_id'] for c in self.criteria), self.kinds)))
        if v4_info and v4_info.get('used'):
            before = {'scope_fix': 'abstain (out of scope)', 'ladder_abstained': 'abstain (insufficient evidence)',
                      'outside_profile_distribution': 'the short-input evidence ladder'}.get(v4_forced, f'TRL {shipped_trl}')
            action = dict(assessment_status='completed', predicted_trl=trl, abstention_reason=None,
                          trl_rationale=(f'TRL {trl} maximises expected Component A under TRL head v4 (report wording, the Qwen3-4B answer to a '
                                         f'nine-stage question{", and the readiness-route signals" if not v4_forced else ""}; P={v4_probs[trl - 1]:.2f}); '
                                         f'without it the engine would have given {before}. '
                                         'Criterion statuses are cumulative up to this level where body-page evidence exists.'),
                          **confidence_fields(v4_probs, trl))
        elif gate_info['fired'] and gate_info['source'] == 'stage_head':
            sp = np.array(gate_info['stage_probabilities'])
            where = (f'{gate_info["high_mass"]:.2f} of its probability on TRL 8 or above (qualified or operational final system)'
                     if gate_info.get('direction') == 'up' else f'{gate_info["low_mass"]:.2f} of its probability on TRL {self.stage.max_override_trl} or below')
            action = dict(assessment_status='completed', predicted_trl=trl, abstention_reason=None,
                          trl_rationale=(f'TRL {trl}: the stage head (readiness profile, LLM yes/no probes and one stage question, trained on reports '
                                         f'from concept stage to operation) puts {where}; the readiness profile alone would have said TRL {profile_trl}. '
                                         'Criterion statuses are cumulative up to this level where body-page evidence exists.'),
                          **confidence_fields(sp, trl))
        elif gate_info['fired']:  # the profile head cannot answer below TRL 4; confidence is the gate's probability that the report is concept-stage or lab-only
            action = dict(assessment_status='completed', predicted_trl=trl, abstention_reason=None,
                          trl_rationale=(f'TRL {trl}: the report reads as concept-stage, theoretical or laboratory/desk work without operation on real observations '
                                         f'(low-readiness gate P={gate_p:.2f}); the readiness profile alone would have said TRL {profile_trl}. '
                                         'Criterion statuses are cumulative up to this level where body-page evidence exists.'),
                          confidence=round(gate_p, 4), uncertainty=dict(kind='trl_interval', lower=1, upper=3))
        else:
            action = dict(assessment_status='completed', predicted_trl=trl, abstention_reason=None,
                          trl_rationale=(f'TRL {trl} maximises expected Component A under the document-level readiness profile '
                                         f'({"profile + LLM yes/no probes" if head_info["head"] == "profile_llm" else "profile-only"} head, '
                                         f'P={probs[trl - 1]:.2f}); criterion statuses are cumulative up to this level where body-page evidence exists.'),
                          **confidence_fields(probs, trl))
        policy = dict(source='athena_v3_profile', regime=regime,
                      route=f'v4_after_{v4_forced}' if v4_forced else 'profile_after_ladder_abstention' if rescued else 'profile',
                      distinct_words=distinct, trl_head_v4=v4_info, shipped_trl=shipped_trl, v4_status=self.v4_status,
                      probabilities=probs.tolist(), expected_component_a=expected.tolist(), profile_counts=prof['counts'],
                      profile_meta=prof['meta'], ladder_action=ladder_action, ladder_peak=ladder['neural_belief'].get('peak'),
                      evidence_stats=rstats, profile_provenance=self.profile.provenance, readiness_head=head_info,
                      evidence_judge=judge_info, low_gate=gate_info, stage_seconds=stage)
        return dict(criterion_status=statuses, evidence_reference=evidence, missing_evidence=missing, criterion_rationale=rationale,
                    details=details, neural_belief=ladder['neural_belief'], retrieval_stats=ladder['retrieval_stats'],
                    action=action, policy=policy)

    def close(self):
        if self.llm is not None:
            self.llm.close(); self.llm = None
        if self.judge is not None:
            self.judge.close(); self.judge = None
        self.v2.close()

