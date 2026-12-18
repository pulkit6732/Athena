"""Non-destructive 13-action Component A expected-utility decoder.

Default probabilities are transparent rule-derived estimates, NOT empirically calibrated.
Held-out calibration parameters may be supplied in settings['calibration']; no public
reference TRLs or case IDs enter inference. Joint interval atoms make q_a coherent.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

REASONS = ('insufficient evidence', 'conflicting evidence', 'ambiguous scope', 'out of scope')


@dataclass(frozen=True)
class Belief:
    p: tuple[float, ...]  # unconditional determinate mass, levels 1..9
    q: float
    coverage: tuple[float, ...]  # P(indeterminate AND interval covers a)
    reasons: tuple[float, ...]  # P(reason accepted), not a categorical reason distribution
    interval: tuple[int, int]
    calibration: str

    def validate(self):
        assert len(self.p) == len(self.coverage) == 9 and len(self.reasons) == 4
        assert all(math.isfinite(v) and 0 <= v <= 1 for v in (*self.p, self.q, *self.coverage, *self.reasons))
        assert abs(sum(self.p) + self.q - 1) < 1e-8
        assert all(v <= self.q + 1e-8 for v in self.coverage)
        assert 1 <= self.interval[0] <= self.interval[1] <= 9


def estimate(observed: dict, settings: dict) -> Belief:
    details, statuses = observed['details'], observed['criterion_status']
    supported = [int(d['kind'].split('_')[1]) for cid, d in details.items()
                 if d['kind'].startswith('level_') and statuses[cid] == 'met']
    peak = max(supported, default=1)
    conflict = any(d.get('conflict') for d in details.values())
    highest_strength = max((d['strength'] for cid, d in details.items()
                            if d['kind'] == f'level_{peak}' and statuses[cid] == 'met'), default=0.)
    q = .08 if peak >= 5 else .22 if peak >= 3 else .48 if supported else .94
    if conflict:
        q = max(q, .65)
    calibration = settings.get('calibration', {})
    # Optional held-out fit: temperature and indeterminate log-odds offset. The identity
    # default explicitly does not claim empirical calibration from five unlabeled reports.
    temperature = float(calibration.get('temperature', 1.))
    offset = float(calibration.get('indeterminate_logit_offset', 0.))
    if not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(offset):
        raise ValueError('Invalid calibration parameters')
    z = max(-40., min(40., math.log(q / (1 - q)) + offset))
    q = 1 / (1 + math.exp(-z))
    # Strong direct test/operation evidence produces a concentrated, but non-degenerate peak.
    scale = (.42 if highest_strength >= .85 else .8) * temperature
    weights = [math.exp(-abs(level - peak) / scale) for level in range(1, 10)]
    p = tuple((1 - q) * w / sum(weights) for w in weights)
    lower = peak if supported else 1
    upper = min(9, peak + (1 if peak >= 5 else 3)) if supported else 9
    interval = (lower, upper)
    coverage = tuple(q if lower <= a <= upper else 0. for a in range(1, 10))
    reasons = (.9 if not conflict else .4, .95 if conflict else .05,
               .15 if supported else .45, .02)
    belief = Belief(p, q, coverage, reasons, interval,
                    calibration.get('provenance', 'uncalibrated rule-derived estimates'))
    belief.validate()
    return belief


def expected_utilities(belief: Belief) -> list[dict]:
    belief.validate()
    padded = (0.,) + belief.p + (0.,)
    actions = [dict(assessment_status='completed', predicted_trl=a, abstention_reason=None,
                    utility=padded[a] + .5 * (padded[a-1] + padded[a+1]) + .5 * belief.coverage[a-1])
               for a in range(1, 10)]
    actions += [dict(assessment_status='abstained', predicted_trl=None, abstention_reason=reason,
                     utility=.25 * (1 - belief.q) + .75 * belief.q + .25 * r)
                for reason, r in zip(REASONS, belief.reasons)]
    return actions


def decode(observed: dict, settings: dict) -> tuple[dict, dict]:
    belief = estimate(observed, settings)
    actions = expected_utilities(belief)
    best = max(actions, key=lambda a: a['utility'])
    # Never mutate observed criterion judgments or citations on abstention.
    result = {k: best[k] for k in ('assessment_status', 'predicted_trl', 'abstention_reason')}
    if best['assessment_status'] == 'completed':
        result['trl_rationale'] = (
            f"TRL {best['predicted_trl']} has the highest expected Component A utility "
            'under the documented rule-derived belief. Missing lower-stage reports do not '
            'erase direct higher-stage evidence; parent/beta scope and component losses '
            'are handled locally, not as global readiness caps.')
    return result, dict(belief=asdict(belief), actions=actions)


def decode_evidence_coupled(observed: dict) -> tuple[dict, dict]:
    neural = observed['neural_belief']
    reason = neural.get('reason')
    if reason is not None:
        action=dict(assessment_status='abstained',predicted_trl=None,abstention_reason=reason)
        return action,dict(source='evidence_coupled_v2',belief=dict(p=[(1-neural['abstention'])*p for p in neural['probabilities']],q=neural['abstention']),
                           supported=neural['supported'],peak=neural['peak'],calibration=neural['calibration'])
    action,policy=decode_neural(observed)
    if action['assessment_status']=='completed' and action['predicted_trl'] not in neural['supported']:
        action['predicted_trl']=neural['peak']
    if action['assessment_status']=='completed':
        action['trl_rationale']='The highest verified stage is supported by in-scope completed evidence. Bounded calibration and a trained ordinal refinement cannot allocate readiness above the verified stage envelope.'
    policy.update(source='evidence_coupled_v2',supported=neural['supported'],peak=neural['peak'])
    return action,policy


def decode_neural(observed: dict) -> tuple[dict, dict]:
    """The primary neural path uses ONLY the trained ordinal/abstention distribution.

    Criterion statuses are not converted into a regex peak or readiness cap. Probability
    normalization is performed in Python precision before the contract/coherence checks.
    """
    neural = observed['neural_belief']
    values = [max(0., float(p)) for p in neural['probabilities']]
    total = sum(values)
    if not math.isfinite(total) or total <= 0 or len(values) != 9:
        raise ValueError('Invalid trained ordinal probability distribution')
    conditional = [p / total for p in values]
    q = max(0., min(1., float(neural['abstention'])))
    p = tuple((1-q) * value for value in conditional)
    def quantile(target):
        cumulative = 0.
        for level, value in enumerate(conditional, 1):
            cumulative += value
            if cumulative >= target:
                return level
        return 9
    interval = (quantile(.1), quantile(.9))
    belief = Belief(p=p, q=q, coverage=tuple(q if interval[0] <= level <= interval[1] else 0. for level in range(1,10)),
                    reasons=(.9*q, .05*q, .05*q, 0.), interval=interval,
                    calibration='Development-family OOF temperature/shared-threshold fit on weak organizer estimates; synthetic abstention controls only')
    belief.validate()
    actions = expected_utilities(belief)
    best = max(actions, key=lambda a: a['utility'])
    result = {k: best[k] for k in ('assessment_status','predicted_trl','abstention_reason')}
    if result['assessment_status'] == 'completed':
        result['trl_rationale'] = ('The trained rank-consistent ordinal head assigns this TRL the highest expected Component A utility. '
                                   'Its inputs are target-conditioned dense retrieval, contrastive NLI and learned cross-criterion evidence pooling; '
                                   'reference estimates and case identifiers are never inference inputs. Calibration is development-only and weakly supervised.')
    return result, dict(belief=asdict(belief), actions=actions, source='trained_ordinal_head',
                        calibration=neural['calibration'], provenance=neural['provenance'])
