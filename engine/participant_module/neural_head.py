"""MIT: trainable evidence pooling, cross-criterion attention and rank-consistent CORAL.

No case IDs, report strings or reference labels are stored in the network. The same
parameters operate on any number/order of dynamically supplied criteria/candidates.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

FEATURE_NAMES = (
    'criterion_entailment', 'criterion_neutral', 'criterion_contradiction',
    'attribution_entailment', 'attribution_neutral', 'attribution_contradiction',
    'dense_criterion', 'dense_target', 'bm25', 'target_overlap', 'metric_density',
    'empirical_ratio', 'future_ratio', 'negative_ratio', 'reference_section',
    'results_section', 'limitations_section', 'methods_section', 'abstract_section',
    'table', 'bare_trl_assertion', 'relative_page', 'criterion_level',
    'requirements_criterion', 'environment_criterion', 'target_criterion',
)
FEATURE_DIM = len(FEATURE_NAMES)


class AthenaReadinessHead(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM, hidden_dim=32, attention_heads=4, dropout=.1):
        super().__init__()
        self.feature_dim, self.hidden_dim = feature_dim, hidden_dim
        self.register_buffer('feature_mean', torch.zeros(feature_dim))
        self.register_buffer('feature_std', torch.ones(feature_dim))
        self.span_ranker = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.input_projection = nn.Linear(2 * feature_dim + 1, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, attention_heads, dropout=dropout, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(hidden_dim), nn.LayerNorm(hidden_dim)
        self.residual_gate = nn.Linear(hidden_dim, hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 2, hidden_dim))
        self.pool_score = nn.Linear(hidden_dim, 1)
        self.ordinal_weight = nn.Linear(hidden_dim * 2, 1)
        self.first_threshold = nn.Parameter(torch.tensor(-3.5))
        self.raw_threshold_steps = nn.Parameter(torch.full((7,), .54))
        self.criterion_calibrator = nn.Linear(hidden_dim, 1)
        self.abstention = nn.Linear(hidden_dim * 2, 1)
        nn.init.zeros_(self.span_ranker[-1].weight)
        nn.init.zeros_(self.span_ranker[-1].bias)
        nn.init.zeros_(self.criterion_calibrator.weight)
        nn.init.zeros_(self.criterion_calibrator.bias)

    def thresholds(self):
        # Ascending thresholds => descending biases, hence P(TRL>k) is nonincreasing.
        return self.first_threshold + torch.cat((self.raw_threshold_steps.new_zeros(1),
                                                F.softplus(self.raw_threshold_steps).cumsum(0)))

    def forward(self, features, candidate_mask=None, criterion_mask=None):
        # features: [batch, dynamic criteria, candidates, feature_dim]
        if candidate_mask is None:
            candidate_mask = torch.ones(features.shape[:-1], dtype=torch.bool, device=features.device)
        if criterion_mask is None:
            criterion_mask = torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
        z = ((features - self.feature_mean) / self.feature_std.clamp_min(.05)).clamp(-8, 8)
        # Frozen NLI provides the initial ranking; the residual scorer is actually trained.
        prior = features[..., 0].clamp_min(1e-5).log() + .5 * features[..., 3].clamp_min(1e-5).log()
        scores = self.span_ranker(z).squeeze(-1) + prior
        weights = scores.masked_fill(~candidate_mask, -1e4).softmax(-1) * candidate_mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        mean = (z * weights.unsqueeze(-1)).sum(-2)
        maximum = z.masked_fill(~candidate_mask.unsqueeze(-1), -1e4).amax(-2)
        maximum = torch.where(candidate_mask.any(-1, keepdim=True), maximum, torch.zeros_like(maximum))
        count = candidate_mask.sum(-1, keepdim=True).float().log1p()
        h = self.input_projection(torch.cat((mean, maximum, count), -1))
        attended, _ = self.attention(h, h, h, key_padding_mask=~criterion_mask, need_weights=False)
        h = self.norm1(h + self.residual_gate(h).sigmoid() * attended)
        h = self.norm2(h + self.ffn(h))
        pooling = self.pool_score(h).squeeze(-1).masked_fill(~criterion_mask, -1e4).softmax(-1)
        pooled = (h * pooling.unsqueeze(-1)).sum(1)
        maximum_h = h.masked_fill(~criterion_mask.unsqueeze(-1), -1e4).amax(1)
        summary = torch.cat((pooled, maximum_h), -1)
        ordinal_logits = self.ordinal_weight(summary) - self.thresholds()
        raw_support = (features[..., 0] * weights).sum(-1).clamp(.001, .999)
        criterion_logits = torch.logit(raw_support) + self.criterion_calibrator(h).squeeze(-1)
        return dict(ordinal_logits=ordinal_logits, criterion_logits=criterion_logits,
                    abstention_logit=self.abstention(summary).squeeze(-1), span_weights=weights)


class EvidenceCoupledReadinessHead(nn.Module):
    """V2: no section/page/table inputs; bounded evidence calibration and null sink."""
    FEATURE_NAMES = ('criterion', 'attribution', 'refutation', 'structural', 'quality', 'domain', 'metric_density')

    def __init__(self, hidden_dim=24, attention_heads=4):
        super().__init__()
        self.kind_embedding = nn.Embedding(13, 8)
        self.projection = nn.Linear(23, hidden_dim)  # mean7 + max7 + mass1 + kind8
        self.attention = nn.MultiheadAttention(hidden_dim, attention_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.residual_layer = nn.Linear(hidden_dim, 1)
        self.ordinal = nn.Linear(hidden_dim * 2, 1)
        self.indeterminate = nn.Linear(hidden_dim * 2, 1)
        self.first_threshold = nn.Parameter(torch.tensor(-3.5))
        self.gaps = nn.Parameter(torch.full((7,), .54))
        nn.init.zeros_(self.residual_layer.weight)
        nn.init.zeros_(self.residual_layer.bias)

    def forward(self, features, candidate_mask=None, kinds=None):
        b,c,k,_ = features.shape
        if candidate_mask is None:
            candidate_mask = torch.ones(b,c,k,dtype=torch.bool,device=features.device)
        if kinds is None:
            kinds = torch.arange(1,c+1,device=features.device).clamp_max(12)
        if kinds.ndim == 1:
            kinds = kinds.expand(b,-1)
        quality = features[...,4].clamp(0,1)
        scores = (10 * quality).masked_fill(~candidate_mask, -1e4)
        null = scores.new_full((b,c,1),3.5)
        weights = torch.cat((null,scores),-1).softmax(-1)[...,1:] * candidate_mask
        mean = (features * weights.unsqueeze(-1)).sum(-2)
        maximum = features.masked_fill(~candidate_mask.unsqueeze(-1),-1e4).amax(-2)
        maximum = torch.where(candidate_mask.any(-1,keepdim=True),maximum,torch.zeros_like(maximum))
        h = self.projection(torch.cat((mean,maximum,weights.sum(-1,keepdim=True),self.kind_embedding(kinds)), -1))
        context,_ = self.attention(h,h,h,need_weights=False)
        h = self.norm(h+context)
        direct = (quality*candidate_mask).amax(-1)
        agree = torch.zeros_like(direct,dtype=torch.bool)
        for j in range(c):
            same_stage_neighbours = (kinds-(kinds[:,j:j+1])).abs()==1
            same_stage_neighbours &= (kinds>=1)&(kinds<=9)&(kinds[:,j:j+1]<=9)
            agree[:,j] = ((direct>=.6)&same_stage_neighbours).any(-1)
        delta = .65 * self.residual_layer(h).squeeze(-1).tanh()
        delta = torch.where((delta>0)&~agree,torch.zeros_like(delta),delta)
        probability = (torch.logit(direct.clamp(.00001,.99999))+delta).sigmoid()
        probability = torch.where(direct>=.72,torch.maximum(probability,direct),probability)
        probability = torch.where(direct<=.30,torch.minimum(probability,direct),probability)
        summary = torch.cat((h.mean(1),h.amax(1)),-1)
        thresholds = self.first_threshold + torch.cat((self.gaps.new_zeros(1),F.softplus(self.gaps).cumsum(0)))
        return dict(criterion_probabilities=probability,criterion_logits=torch.logit(probability.clamp(.00001,.99999)),
                    ordinal_logits=self.ordinal(summary)-thresholds,abstention_logit=self.indeterminate(summary).squeeze(-1),
                    span_weights=weights,residual=delta,direct=direct,null_mass=1-weights.sum(-1))


def coupled_distribution(raw, supported, peak, ordinal_weight=.1):
    """Refinement can NEVER put mass on an unsupported higher readiness stage.

    The requested [1,peak+1] envelope alone would still allow hallucinating peak+1.
    We additionally restrict mass to verified adjacent stages, with peak anchored .9.
    """
    result = torch.zeros_like(raw)
    if peak is None or not supported:
        return result
    allowed = [s for s in supported if abs(s-peak)<=1]
    index = torch.tensor([s-1 for s in allowed],device=raw.device)
    result[index] = raw[index].clamp_min(0)
    if result.sum()<=0:
        result[peak-1]=1
    result = result/result.sum()
    result *= ordinal_weight
    result[peak-1] += 1-ordinal_weight
    return result


def ordinal_probabilities(logits, temperature=1., offset=0.):
    cumulative = (logits / temperature + offset).sigmoid()
    return torch.cat((1 - cumulative[..., :1], cumulative[..., :-1] - cumulative[..., 1:],
                      cumulative[..., -1:]), -1).clamp_min(0)
