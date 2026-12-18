"""TRL head v4 (phase 23): one multinomial logistic regression over the report text and the engine's own signals.

Inputs, all computed from the summary region the LLM probes already read:
  T  TF-IDF of words and word pairs (vocabulary and IDF fitted offline; sublinear tf, L2-normalised rows)
  D  the Qwen3-4B (nf4) log-probabilities of the digits 1-9 for a nine-option stage question
  E  the 43 stage-head inputs of the readiness route (32 profile values, 7 Qwen3-1.7B probe answers, 4 A-D stage log-probs)
     and a flag; zeros + flag 1 when the shipped engine would not have reached the readiness route (short or abstained input)
D and E are z-scored and scaled by dense_weight before joining T. Decision: the TRL that maximises expected Component A.
Trained on 670 NASA TechPort documents (TRL fields set by NASA) and 247 USGS reports (organizer estimates and team labels),
chosen by grouped cross-validation on that training data only. Pure numpy at run time; reproduces scikit-learn to 1e-9.
"""
import json, math, re
from pathlib import Path

import numpy as np

A_SCORE = np.array([[1.0 if i == j else 0.5 if abs(i - j) == 1 else 0.0 for j in range(9)] for i in range(9)])
TOKEN = re.compile(r'(?u)\b[a-zA-Z][a-zA-Z]{2,}\b')
PROBES = ('operational_delivery', 'field_validated', 'limited_validation', 'field_system', 'software_release', 'example_only',
          'actual_event_operation')
STAGE9_QUESTION = (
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


class TrlHeadV4:
    def __init__(self, path: Path, judge_catalog_id: str):
        d = json.loads(Path(path).read_text(encoding='utf-8'))
        if d.get('format') != 'athena-trlhead-v4' or d.get('stage9_question') != STAGE9_QUESTION:
            raise ValueError('TRL head v4 asset does not match the feature / question contract')
        if d.get('judge_catalog_id') != judge_catalog_id:
            raise ValueError('TRL head v4 was fitted on a different LLM than evidence_judge')
        self.vocab = d['vocabulary']
        self.idf = np.array(d['idf'], dtype=float)
        self.coef = np.array(d['coef'], dtype=float)
        self.intercept = np.array(d['intercept'], dtype=float)
        self.classes = [int(c) for c in d['classes']]
        self.mean, self.scale = np.array(d['dense_mean'], dtype=float), np.array(d['dense_scale'], dtype=float)
        self.dense_weight = float(d['dense_weight'])
        self.scope_min_coverage = float(d['scope_min_coverage'])
        self.provenance = d.get('provenance', '')
        if (self.coef.shape != (len(self.classes), len(self.idf) + len(self.mean)) or len(self.vocab) != len(self.idf)
                or not all(1 <= c <= 9 for c in self.classes)):
            raise ValueError('TRL head v4 asset has inconsistent shapes')

    def text_vector(self, text: str) -> np.ndarray:
        words = TOKEN.findall(text.lower())
        grams = words + [f'{a} {b}' for a, b in zip(words, words[1:])]
        counts = {}
        for g in grams:
            j = self.vocab.get(g)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        v = np.zeros(len(self.idf))
        for j, c in counts.items():
            v[j] = (1.0 + math.log(c)) * self.idf[j]
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    @staticmethod
    def engine_vector(profile_x, probes7, mc4):
        """The 43 readiness-route inputs + missing flag, exactly as the training runs recorded them (profile rounded to 6, A-D to 2)."""
        if not profile_x or not probes7 or not mc4:
            return [0.0] * 43 + [1.0]
        return ([round(float(x), 6) for x in profile_x] + [float(probes7[q]) for q in PROBES]
                + [round(float(mc4[k]), 2) for k in 'ABCD'] + [0.0])

    def probabilities(self, text: str, mc9, engine_vec) -> np.ndarray:
        dense = (np.asarray(list(mc9) + list(engine_vec), dtype=float) - self.mean) / self.scale * self.dense_weight
        x = np.concatenate([self.text_vector(text), dense])
        with np.errstate(all='ignore'):
            logits = self.coef @ x + self.intercept
        out = np.zeros(9)
        if not np.all(np.isfinite(logits)):
            return out
        p = np.exp(logits - logits.max()); p /= p.sum()
        for c, v in zip(self.classes, p):
            out[c - 1] = v
        return out

    @staticmethod
    def decide(probs: np.ndarray) -> int:
        return int((probs @ A_SCORE).argmax()) + 1
