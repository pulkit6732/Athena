# Phase 25 plan: more real data (written before any engine run on the new sets)

Request (2026-12-17): look for open-source hackathon projects on GitHub and train from them if they hold usable data; download
NASA data where needed, above all for the weak levels.

## What the GitHub search found (2026-12-17)

13 public repositories from APCTT 2026 hackathon teams and related TRL tools. Most reuse the organiser's 99-case USGS set,
which Athena already trains on (organiser labels). Synthetic examples written by the teams (for example
agam-jain004/APCTT eval/gold `fake_*.txt`, the skyparado `EX-001` example) are not used. The only new real documents:
20 NASA NTRS reports in skyparado/APCTT-Hackathon-2026 (MIT), each labelled by that team ("team judgement from report text"),
19 of them with a PDF and 18 of those with a completed label.

## New data (all real, frozen by scripts/phase25/p25_build.py before any engine run)

| Set | Documents | Label | Use |
|---|---|---|---|
| T25 | unused TechPort PDFs, new technology groups, alternate half | NASA trlCurrent | training |
| H25 | the other half (plus every TRL 8-9 document) | NASA trlCurrent | **single held-out evaluation** |
| NTRS | NTRS reports matched by title to completed TRL 8-9 TechPort projects (ntrs_match.py, score >= 0.5) | NASA trlCurrent of the matched project | training only |
| PEER | the skyparado NTRS reports | that team's judgement | outside check only, never trained on |

Why the peer cases are not trained on: 18 cases cannot move a head trained on ~1,400 rows, while they are the only labels
in reach that were set by neither NASA, USGS nor us. Scoring them once is worth more than adding them to training.
Known label risk for NTRS: a report found by title may describe the project before it reached its final TRL.

## Steps

1. Shipped engine 0.5.7 runs on T25, H25, NTRS, PEER (engine features); Qwen3-4B digit features and summary text for all four.
2. v6 head: same model family, grid (T/TDE x C 1/4/16 x balanced) and GroupKFold(5) criterion (maximum level-balanced A) as
   phase 24, on training rows only = phase 24 training rows + T25 + NTRS. H25 and PEER are never read in this step.
3. Single evaluation on H25 and PEER: shipped 0.5.7 (real engine run), v5 = candidate 0.7.0-desc (computed offline; the
   0.7.0 engine matched the offline head on 438/438 cases in phase 24), v6. Paired bootstrap (10,000) of v6 minus v5.
4. Decision: build candidate 0.8.0 with v6 only if v6 mean A on H25 is above v5; otherwise keep 0.7.0-desc. PEER is reported
   next to it and cannot change the decision. No threshold is changed after seeing a result. No fabricated or synthetic data.

## Frozen sets (p25_build.py, before any engine run)

T25 212 {2: 4, 3-6: 50 each, 7: 8}; H25 211 {2: 3, 3-6: 50 each, 7: 8}; NTRS 16 {8: 6, 9: 10}; PEER 18 {2: 2, 3: 1, 4: 4, 5: 2,
6: 3, 7: 4, 9: 2}. No unused technology group with a PDF remains at TRL 1, 8 or 9, so H25 has no case at those levels: H25
measures TRL 2-7 only. TRL 8-9 can be checked only on PEER (2 cases at TRL 9), which is too small to show anything at TRL 9.
