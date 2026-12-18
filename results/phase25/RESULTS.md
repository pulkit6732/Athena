# Phase 25 results: peer repositories, fresh NASA data and the v6 head (engine 0.8.0), 2026-12-17/18

Plan written before any engine saw the new documents: PLAN.md. No fabricated or synthetic data was used. Score (Component A):
exact 1, off by one 0.5, abstain 0.25, else 0.

## Data
- GitHub: 13 public repositories from APCTT 2026 teams and TRL tools were checked. Most reuse the organisers' 99 USGS cases,
  which Athena already trains on. Team-written synthetic examples were not used. The only new real documents were 20 NASA NTRS
  reports in skyparado/APCTT-Hackathon-2026 (MIT) with that team's labels; 18 have a PDF and a completed label (PEER).
- T25 / H25: unused TechPort PDFs from technology groups never used before, alternate halves. T25 212, H25 211 (TRL 2: 4/3,
  TRL 3-6: 50 each, TRL 7: 8 each). No unused group with a PDF is left at TRL 1, 8 or 9.
- NTRS: completed TRL 8-9 TechPort projects matched to NTRS reports by title (ntrs_match.py, score >= 0.5, public PDF,
  publication year inside the project years): 16 of 219 projects matched (TRL 8: 6, TRL 9: 10). Training only.

## v6 choice (fit_v6.json)
GroupKFold(5) on training rows only (phase 24 rows + T25 + NTRS): TDE, C 1, balanced, CV level-balanced A 0.492.

## Single evaluation (EVAL_V6.json)
| | Shipped 0.5.7 | v5 (0.7.0-desc) | v6 |
|---|---:|---:|---:|
| H25 mean A (211) | 0.190 | 0.510 | 0.555 |
| H25 exact / within one | 6 / 49 | 66 / 149 | 71 / 163 |
| H25 vs trlBegin | 0.460 | 0.332 | 0.315 |
| PEER mean A (18) | 0.222 | 0.528 | 0.556 |
| PEER exact / within one | 1 / 7 | 6 / 13 | 8 / 12 |

H25 exact per level, v6 (v5): TRL 2 1/3 (1), 3 22/50 (19), 4 30/50 (34), 5 11/50 (6), 6 2/50 (0), 7 5/8 (6).
PEER exact per level, v6: TRL 2 1/2, 3 1/1, 4 0/4, 5 1/2, 6 1/3, 7 3/4, 9 1/2.
Paired bootstrap (10,000), v6 minus v5: H25 +0.045 [95% 0.017, 0.074]; PEER +0.028 [-0.111, 0.194] (not significant).
v6 minus shipped 0.5.7: H25 +0.365 [0.310, 0.418]; PEER +0.333 [0.139, 0.556].
Decision rule in PLAN.md met (v6 above v5 on H25): candidates/stage1_v080 built with the v6 weights.

## Still weak (stated plainly)
- TRL 6: 2/50 exact on H25. TRL 5: 11/50.
- TRL 1, 8, 9: no fresh test exists; PEER has 2 cases at TRL 9 only.
- Against trlBegin, v6 is below the shipped engine (0.315 vs 0.460).
- NTRS labels come from a title match; a report can describe an earlier stage of the project.
- Not APCTT-compliant: package hash not recomputed; not a submission. FINAL_0.5.7 is untouched.

## Engine 0.8.0 (candidates/stage1_v080) integration (V080_PARITY.json)
0.7.0-desc code unchanged + v6 weights (numpy/scikit-learn parity on 229 cases, max difference 3.3e-16). Run end to end
through harness_run.py: same TRL as the offline v6 on 229/229 cases (H25 211, PEER 18), 0 failures. Time per case on the
RTX 5060 Laptop (8 GB cap): H25 median 6.7 s, max 17.4 s; PEER median 11.7 s, max 19.8 s.

Before publication, 108 vocabulary entries of the TF-IDF part that held e-mail fragments of third parties (contact lines in
the public source text, with the names next to them) were disabled (p25_scrub.py). The cleaned head gives the same TRL as
the tested one on all 229 H25 and PEER cases (largest probability change 0.041), so every number above still holds.
Published asset sha256 e031deee475754288f61fceb780c5ba5f55dbc9b698b0ca2ce24fa7713cda2be.
