# Phase 23 head selection (written before the TEST set was scored with any new head)

Rule fixed in advance (tp_fit.py docstring): GroupKFold(5) on TRAIN only (670 TechPort TRAIN + 247 USGS pool reports),
choose the maximum level-balanced Component A (each TRL 1-9 weighs the same). TEST (168 TechPort) and USGS batches E/F are
not read by any selection script.

| Candidate family | Best setting | CV level-balanced A | CV mean A | CV TechPort lvl-bal | CV USGS mean A | Receipt |
|---|---|---:|---:|---:|---:|---|
| **T+D+E, D from Qwen3-4B** | C 4, balanced | **0.486** | 0.583 | 0.447 | 0.735 | fit_cv_text_4b.json |
| D+E, D from Qwen3-4B | C 0.05, balanced | 0.477 | 0.485 | 0.408 | 0.719 | fit_cv_4b.json |
| H+D+E, Qwen3-4B layer 21 | C 0.01, balanced | 0.459 | 0.556 | 0.423 | 0.715 | fit_cv_4b.json |
| T+D+E, D from Qwen3-1.7B | C 4, balanced | 0.453 | 0.541 | 0.399 | 0.741 | fit_cv_text.json |
| D+E, D from Qwen3-1.7B | C 0.05, balanced | 0.441 | 0.457 | 0.370 | 0.700 | fit_cv.json |
| E only (shipped engine's own head inputs) | C 0.05, balanced | 0.330 | 0.356 | 0.225 | 0.707 | fit_cv.json |

T = TF-IDF (1-2 grams) of the engine's summary region; D = nine stage-digit log-probs; E = the engine's 43 stage-head inputs;
H = mean-pooled hidden state (PCA 256 inside each fold).

**Chosen: T+D+E with D from Qwen3-4B (nf4), logistic regression C=4, class_weight balanced, decision = expected-A argmax.**

Scope rule (chosen on TRAIN + USGS wrong-target cases, not TEST): keep the shipped out-of-scope abstention only when
target coverage < 0.8. Both the pre-registered rule (keep every shipped out-of-scope abstention) and this fix are reported.

Secondary, not used for choice (cv_begin.py): on TechPort TRAIN the same features score about the same against NASA trlBegin
as against trlCurrent (mean A 0.44-0.53 vs 0.43-0.44), so the difficulty is mostly weak signal in short proposal summaries,
not only label timing.

## Replication pre-registration (2026-12-17, written before any engine run on the replication documents)

The TEST set is spent. A second TechPort set is drawn by `scripts/phase23/tp_replicate.py` (seed 4923, up to 15 groups per
level, no project and no technology group from pool.json). The integrated engine `candidates/stage1_v060_tp` is run once on
it, unchanged, beside the shipped 0.5.7 engine. Reported: mean A, level-balanced A over the levels present, exact and
within-one counts per level, against NASA trlCurrent (primary) and trlBegin (secondary). No head, threshold or rule may be
changed on the basis of this set; if the result is worse than TEST, that is reported as it is.
