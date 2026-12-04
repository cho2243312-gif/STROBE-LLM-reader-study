# LLM-assisted auditing of STROBE reporting

This repository contains the article identifiers, reference labels, model ratings, reader judgments, study prompt and statistical code for a three-phase evaluation of STROBE reporting. The primary reader study included 100 manuscripts, 34 checklist items per manuscript and four readers. Each manuscript–item pair contributed two standalone and two AI-assisted observations.

## Reproduce the results

Run these commands from the repository root. The primary analysis uses Python 3, NumPy and pandas (tested with NumPy 2.0.2 and pandas 2.3.3). It reads the released CSV files and writes tables to a new directory named `results/`. The model ratings are provided, so reproduction requires no model calls.

```sh
python3 -m pip install numpy==2.0.2 pandas==2.3.3
python3 code/analyze.py
```

For the sensitivity analyses, run the following after the primary analysis. The R scripts use jsonlite, lme4, lmerTest and pbkrtest. To install them once, run `install.packages(c("jsonlite", "lme4", "lmerTest", "pbkrtest"))` in R.

```sh
python3 code/anchoring.py
Rscript code/supportive_gee.R
Rscript code/mixed_effects.R
```

## Results guide

| Question | Output in results/ |
|---|---|
| How did the models and readers perform in each phase? | metrics_ci.csv, confusion_matrices.csv |
| What are the primary reader counts, paired contrasts and timing estimates? | reader_counts.csv, contrasts_ci.csv, time_summary.csv |
| How did item-specific errors and simulated routing affect performance and workload? | phase1_item_ranking.csv, phase3_item_confusions.csv, metrics_ci.csv, routing_workloads.csv |
| How well did entropy identify errors? | analysis_settings.json, risk_coverage.csv |
| How often did readers select the reconstructed model suggestion? | anchoring.csv, anchoring_mc_sensitivity.csv |
| How often did the evidence support the displayed judgment? | evidence_audit_counts.csv |
| What did the sensitivity models estimate? | supportive_gee.csv, mixed_effects/mixed_model_contrasts.csv, mixed_effects/logistic_item_random_contrast.csv and mixed_effects/*_bootstrap_summary.json |

The primary check is 5,966 correct AI-assisted judgments and 5,997 correct standalone judgments out of 6,800 in each mode. For AI-assisted identification of a reference No, 321 of 448 reference No judgments were detected and 321 of 707 predicted No judgments were correct. The paired primary confidence intervals resample manuscripts with all their items and readers (2,000 draws, seed 20261117). The mixed-effects outputs include singular-fit diagnostics.

## Released data

| File in data/ | Unit and fields |
|---|---|
| articles.csv | One included article per row. Join study_id to paper within phase. DOI values were extracted from the PDFs. doi_status records verification status. |
| development_ratings.csv | One Phase 1 or 2 manuscript–item pair. ref is the expert judgment. reader1 through reader3 are reader judgments. |
| model_ratings.csv | One model judgment per phase, model, paper, item and run. Contains the original status for 37,400 judgments across 1,100 runs. |
| reader_ratings.csv | One primary-study reader observation per paper, item and reader. ref is the expert judgment, mode is the assigned workflow and response is the final analytic judgment. |
| reader_times.csv | Manual review time in minutes per manuscript, reader and mode. |
| runtime_logs.csv | Model execution time in seconds per run. For the modeled parallel and sequential scenarios the analysis uses the maximum and sum of the five run durations, respectively. |
| evidence_audit.csv | One audited worksheet entry per row. displayed is the suggestion paired with the original evidence. support records the final support assessment. The 100 random cases and 50 additional disagreement cases are summarized separately. Page accuracy uses only verified quotations from displayed Yes judgments. |

The original system and user prompts are in `prompt.txt`. For analysis, Partial maps to No and NA represents Not Applicable. A tie for the most frequent category yields Indeterminate and counts as incorrect. The uncertainty rule sends pairs with entropy above 0.60 bits for review. The reconstructed five-run mode can differ from the suggestion recorded in the reader worksheet. The evidence audit uses the recorded suggestion. Source article access is through the DOI list.
