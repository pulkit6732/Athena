# Phase 24 plan (written 2026-12-17, before the description set exists or any engine has seen it)

Goal: measure and improve TRL 1, 8 and 9 with real labels. All phase 23 TechPort PDFs at those levels are used, so the new
documents are NASA TechPort project descriptions (NASA text, NASA trlCurrent), rendered unchanged to PDF by
scripts/phase24/tp_desc.py, kept apart by technology group from every phase 23 set, split by group into DTRAIN and DTEST.

No fabricated evaluation data. Synthetic text, if any is used, is training-only, tagged synthetic in its file, and never
enters DTEST, the phase 23 replication set, or any reported score.

Order (each step's script and receipt are kept):
1. Measure the UNCHANGED engines (shipped 0.5.7 and phase 23 candidate 0.6.0-tp) on DTEST once. This is the honest
   TRL 1/8/9 reading of the current head.
2. Fit a v5 head on TRAIN data only (phase 23 TechPort TRAIN + USGS pool + DTRAIN), chosen by grouped 5-fold CV on that
   training data with the phase 23 criterion (maximum level-balanced Component A). DTEST is not read by any fitting script.
3. Score the chosen v5 once on DTEST and once on the phase 23 replication set (fresh for v5: it played no part in choosing v5).
   Reported beside the step 1 numbers, for all cases and for cases whose text names no TRL number (states_trl false).
4. If v5 is not better, the result is reported as it is and 0.6.0-tp stays the candidate. No threshold is loosened.
Primary label trlCurrent; trlBegin reported as secondary.
