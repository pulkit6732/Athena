# Athena

Athena reads a technical report (PDF) and gives the technology a readiness level, TRL 1 to 9, along with the pages and
quotes it used to decide. We built it for the APCTT 2026 technology readiness hackathon, whose final was held at Techfest,
IIT Bombay. After submitting our competition package we kept working on it, mainly on the levels where it was weak.

This repository holds the engine (version 0.8.0), the scripts we used to collect data, train and test it, and the raw result
files behind every number on this page.

## What it does

You give Athena one or more PDF reports and a short description of the technology being assessed. It returns:

- a TRL from 1 to 9, or an abstention when the report is not about that technology;
- for each criterion of the APCTT checklist, whether it is met, with up to three page references and exact quotes;
- a confidence value.

Quotes are always copied character for character from the PDF. A quote being exact does not mean it truly supports the
claim, so a person still has to read the cited pages.

## How it works

1. Text is pulled from each PDF page. Covers, contents pages and reference lists are set aside.
2. Passages about the target technology are found with a small sentence model (MiniLM) and checked against each checklist
   level with a natural language inference model (DeBERTa). Passages about other things are dropped.
3. If almost nothing in the report is about the target, Athena abstains with "out of scope".
4. A readiness profile is built from document features and short yes/no questions answered by Qwen3-1.7B.
5. The final level is chosen by a logistic regression (the "v4 head") that combines three things: the words in the report's
   summary pages, how Qwen3-4B answers a nine-option question about the project's stage, and 43 numbers from the earlier
   steps.
6. Qwen3-4B also chooses which quote is shown first for each met criterion.

All models are small open models used as they are, without fine-tuning. Everything we trained ourselves is a set of
logistic regressions and one small neural head, stored as plain weight files in `engine/assets/`. It runs offline on one
8 GB GPU; without a GPU it skips the language model steps.

## Results

All labels below come from outside the team: NASA's own TRL field for each TechPort project (`trlCurrent`), the
organisers' estimates for the USGS reports, or another hackathon team's labels. We wrote down how each test would be scored
before running it, and each test set was scored once. Scoring follows the hackathon: 1 for the exact level, 0.5 for one
level off, 0.25 for abstaining, 0 otherwise.

### 211 NASA reports Athena had never seen (TRL 2 to 7)

| | Competition version 0.5.7 | 0.7.0 | 0.8.0 (this release) |
|---|---|---|---|
| Score | 0.19 | 0.51 | 0.55 |
| Exact level | 6 | 66 | 71 (34%) |
| Within one level | 49 | 149 | 163 (77%) |

The gain from 0.7.0 to 0.8.0 is +0.045 (95% interval +0.017 to +0.074, paired bootstrap).

Exact level by TRL for 0.8.0: TRL 2: 1 of 3, TRL 3: 22 of 50, TRL 4: 30 of 50, TRL 5: 11 of 50, TRL 6: 2 of 50,
TRL 7: 5 of 8.

### 18 NASA reports labelled by another team

The team behind [skyparado/APCTT-Hackathon-2026](https://github.com/skyparado/APCTT-Hackathon-2026) published NASA NTRS
reports with their own TRL judgements. We never trained on them. 0.8.0 scores 0.56 (8 exact, 12 within one level) against
0.53 for 0.7.0 and 0.22 for 0.5.7. With 18 cases the difference between 0.7.0 and 0.8.0 is not meaningful.

### TRL 1, 8 and 9

No unused NASA report PDFs are left at these levels, so the only test we have is on 348 NASA project descriptions (TRL 1
to 9) made into PDFs, measured with 0.7.0: TRL 1: 15 of 59 exact, TRL 8: 3 of 16, TRL 9: 0 of 13.

## Where it is weak

- **TRL 6** is almost never given correctly (2 of 50). **TRL 5** is right about one time in five.
- **TRL 1, 8 and 9** have little real test data, and what there is says Athena is weak there. 0.8.0 adds 16 NASA reports
  at TRL 8 and 9 to training, but we have no fresh test at those levels to show whether that helped.
- NASA's TRL belongs to the whole project, not to the single report. A report written early in a project can describe an
  earlier stage. Scored against the level each project started at, the older 0.5.7 does better than 0.8.0 (0.46 against
  0.32 on the 211 reports).
- Most training and test documents come from NASA and USGS. Other kinds of reports have not been tested.
- No independent TRL expert has checked Athena's answers or its quotes.
- 0.8.0 is a research release, not the package we submitted to the competition (that was 0.5.7). Its declared package
  hash has not been recomputed for the organisers' kit.

## Running it

Athena is a participant module for the APCTT participant kit (version 0.5.0), which provides the server, the checklist and
the worker environment. The kit and the model weights are not in this repository.

1. Get the APCTT participant kit 0.5.0 and its model catalogue (`all-minilm-l6-v2`, `deberta-v3-base-zeroshot-v2.0-c`,
   `qwen3-1.7b`, `qwen3-4b-instruct-2507-nf4`). Set `APCTT_MODEL_STORE` to the folder holding them.
2. Copy `engine/` into the kit as your package folder. The entry point is
   `participant_module.adapter:AssessmentModule` and the settings are in `engine/submission.json`.
3. To run a folder of requests outside the server, copy `scripts/` into the kit folder (the runner reads the kit's
   `src/` and `contracts/`) and use `python scripts/phase20/harness_run.py engine REQUESTS_DIR OUT_DIR --vram-gb 8`.

Tested with Python 3.12, torch 2.11 (CUDA 12.8), transformers 5.19 and numpy 2.5 on an RTX 5060 Laptop GPU (8 GB).
On that machine a report takes about 7 seconds (median over 211 reports); the longest of all 229 test reports took 20
seconds. Run end to end, the packaged engine gave the same answer as our test scripts on all 229.

## Repository layout

```
engine/             the 0.8.0 package: participant_module/ (code), assets/ (trained weights), submission.json
scripts/phase20/    batch runner and feature tools
scripts/phase23/    NASA TechPort data, the v4 head, training and testing
scripts/phase24/    NASA project descriptions as a source for TRL 1, 8 and 9
scripts/phase25/    fresh NASA data, NTRS reports for TRL 8 and 9, the 0.8.0 head
results/            plans written before each test, case lists, and the result files
```

Each `results/phaseNN/` folder has a `PLAN.md` or `SELECTION.md` written before testing and a `RESULTS.md` with the numbers.

## Data and credits

- NASA TechPort (techport.nasa.gov) and NASA NTRS (ntrs.nasa.gov): public project records, TRL fields and reports.
- USGS: the public sample reports and TRL estimates provided by the hackathon organisers.
- APCTT: the hackathon, the checklist and the participant kit.
- skyparado/APCTT-Hackathon-2026 (MIT): the 18 labelled NTRS reports used as an outside check.
- Models: all-MiniLM-L6-v2 (Apache-2.0), deberta-v3-base-zeroshot-v2.0-c (MIT), Qwen3-1.7B and
  Qwen3-4B-Instruct-2507 (Apache-2.0).

No PDFs, report text or model weights from these sources are included here. The case lists in `results/` name the NASA
projects and reports so anyone can fetch them again.

## Licence

MIT, see `LICENSE`. Third-party notices are in `engine/participant_module/THIRD_PARTY_NOTICES.md`.
