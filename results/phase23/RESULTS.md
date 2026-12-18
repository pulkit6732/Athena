# Phase 23 results: TRL head v4 (engine candidate stage1_v060_tp), 2026-12-17

Every number below was measured by a script that left a receipt in this folder. Labels are NASA TechPort project fields
(trlCurrent primary, trlBegin secondary) or the USGS batch labels already used in phases 20-21; no label was set or edited by
the team in phase 23. Component A: exact 1, off by one 0.5, abstain 0.25, else 0.

## What changed
- New head (`participant_module/trl_head_v4.py`, asset `assets/athena_trlhead_v4.json`): logistic regression over TF-IDF of
  the report summary region + Qwen3-4B digit log-probs for a nine-stage question + the engine's 43 readiness inputs. Chosen
  by grouped CV on TRAIN only (SELECTION.md).
- It decides every in-scope case, including short documents and ladder abstentions, which the shipped engine sent to the
  short-input ladder or abstained on. Out of scope now needs domain top-5 < 0.5 AND target coverage < 0.8.
- If the head fails on a case, the engine returns exactly the shipped engine's answer.

## 1. Frozen TEST set (168 TechPort, scored once; TEST_RESULT.json)
| | Shipped 0.5.7 | v0.6.0-tp |
|---|---:|---:|
| mean A vs trlCurrent | 0.210 | 0.516 |
| exact / within one | 13 / 35 | 57 / 115 |
| per-level exact, TRL 1..9 | | 0/8, 8/20, 10/21, 9/20, 4/21, 4/21, 12/22, 10/21, 0/14 |
| mean A vs trlBegin | 0.374 | 0.275-0.286 |
USGS E (16): 0.594 -> 0.594. USGS F (22): 0.841 -> 0.932.

## 2. Integration parity (V060_PARITY.json)
The integrated engine, run end to end through harness_run.py, reproduces the offline head's TRL on 206/206 cases
(168 TechPort test, 16 USGS E, 22 USGS F); 0 failures.

## 3. Fresh replication set (90 TechPort, never pooled/trained/tested; REPLICATION_RESULT.json, pre-registered)
Drawn by tp_replicate.py (seed 4923), 15 projects per level, TRL 2-7 only: no unused TechPort project remains at TRL 1, 8, 9.
| | Shipped 0.5.7 | v0.6.0-tp |
|---|---:|---:|
| mean A vs trlCurrent | 0.239 | 0.589 |
| exact / within one | 8 / 23 | 38 / 67 |
| per-level exact, TRL 2..7 | 8, 0, 0, 0, 0, 0 (of 15) | 4, 6, 12, 7, 2, 7 (of 15) |
| mean A vs trlBegin | 0.422 | 0.328 |
Paired bootstrap (10 000 resamples) of v0.6.0-tp minus shipped: trlCurrent +0.350 [95% 0.242, 0.456];
trlBegin -0.094 [95% -0.197, 0.011].

## Still weak or unmeasured (stated plainly)
- TRL 1: 0/8 exact on TEST. TRL 9: 0/14 on TEST and 0/4 on USGS E. No fresh data exists to re-measure TRL 1, 8 or 9.
- TRL 6: 2/15 exact on replication, 4/21 on TEST.
- The head predicts the TRL a project reached (trlCurrent); it agrees less with trlBegin than the shipped engine did.
- Most TechPort documents are 1-page SBIR briefing charts, not full TRL assessment reports.
- USGS E TRL 8 went from 1/2 to 0/2.
- Not APCTT-compliant: the declared package hash was not recomputed and this is not a submission.
