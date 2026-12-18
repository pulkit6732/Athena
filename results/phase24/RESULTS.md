# Phase 24 results: real data for TRL 1, 8, 9 and the v5 head (engine candidate stage1_v070_desc), 2026-12-17

Plan written before any engine saw the new documents: PLAN.md. No fabricated or synthetic data was used anywhere, for training
or evaluation. Labels are NASA TechPort project fields (trlCurrent primary, trlBegin secondary); no label was set by the team.
Component A: exact 1, off by one 0.5, abstain 0.25, else 0.

## Data
- No other TRL-labelled data exists on this laptop (search of a full index of every file on its drives, read-only).
- No public benchmark of TRL-labelled documents was found; in the largest published set only the NASA labels are independent
  (CORDIS/DOE labels there were assigned by annotators with a rubric).
- New real source: completed TechPort projects with no public PDF but a NASA-written description (>= 150 words). Text rendered
  unchanged to a plain PDF (tp_desc.py; all body words read back). Disjoint by project and technology group from phase 23.
  DTRAIN 348 and DTEST 348, each TRL 1: 59, 2-6: 35 each, 7: 85, 8: 16, 9: 13. About 1 in 10 descriptions names a TRL number
  ('states_trl'); results without them are reported too.

## Step 1: current engines, unchanged, on DTEST (STEP1_RESULT.json)
| | Shipped 0.5.7 | 0.6.0-tp |
|---|---:|---:|
| mean A | 0.253 | 0.351 |
| exact (of 348) | 24 | 70 |
| TRL 1 / 8 / 9 exact | 5/59, 0/16, 0/13 | 0/59, 1/16, 0/13 |

## Steps 2-3: v5 (fit_v5.json, EVAL_V5.json, BREAKDOWN_V5.json)
Chosen by GroupKFold(5) on TRAIN only (670 TechPort + 247 USGS + 348 DTRAIN): T+D+E, C 1, balanced, CV level-balanced A 0.489.
Scored once:
| | Shipped 0.5.7 | 0.6.0-tp | v5 |
|---|---:|---:|---:|
| DTEST mean A | 0.253 | 0.351 | 0.410 |
| DTEST exact / within one | 24 / 91 | 70 / 174 | 90 / 195 |
| DTEST, descriptions naming no TRL | 0.255 | 0.336 | 0.394 |
| DTEST vs trlBegin | 0.369 | 0.366 | 0.414 |
| Replication (90 PDFs) mean A | 0.239 | 0.589 | 0.606 |
| Replication vs trlBegin | 0.422 | 0.328 | 0.339 |

DTEST exact per level, v5 (0.6.0-tp): TRL1 15/59 (0), 2 28/35 (16), 3 1/35 (10), 4 3/35 (6), 5 3/35 (8), 6 0/35 (1), 7 37/85 (28),
8 3/16 (1), 9 0/13 (0). Replication exact per level, v5: 2 5/15, 3 7/15, 4 15/15, 5 5/15, 6 0/15, 7 9/15.
Paired bootstrap, v5 minus 0.6.0-tp: DTEST +0.059 [95% 0.017, 0.102]; replication +0.017 [-0.028, 0.067] (not significant).

## Integration (V070_PARITY.json)
candidates/stage1_v070_desc = 0.6.0-tp code unchanged + v5 weights (numpy/scikit-learn parity 438 cases, max diff 3.9e-16).
Run end to end through harness_run.py: same TRL as the offline v5 on 438/438 cases, 0 failures.

## Still weak (stated plainly)
- TRL 9: 0/13 on DTEST, 0 on every set so far. Only 31 real TRL 9 training examples exist.
- TRL 8: 3/16. TRL 1 improved (0 -> 15/59) but is still mostly missed.
- On descriptions v5 favours TRL 2 and 7: TRL 3-6 got worse (3: 10 -> 1 of 35, 6: 0 of 35).
- TRL 6 is weak everywhere (replication 0/15).
- Against trlBegin on the PDF replication set, both new heads stay below the shipped engine (0.34 vs 0.42).
- Not APCTT-compliant: package hash not recomputed; not a submission. FINAL_0.5.7 is untouched.
