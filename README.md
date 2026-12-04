This prompt was developed to assess reporting against the STROBE checklist in a study of large language models and human readers.

| File | Description |
| --- | --- |
| [prompt.txt](prompt.txt) | System and user prompts used in all three study phases. |
| [data/articles.csv](data/articles.csv) | Study IDs and DOIs of the 140 included articles. |
| [data/development_ratings.csv](data/development_ratings.csv) | Expert reference labels and reader ratings for Phases 1 and 2. |
| [data/model_ratings.csv](data/model_ratings.csv) | Item-level model ratings from five runs per model and article. |
| [data/reader_ratings.csv](data/reader_ratings.csv) | Expert reference labels and final reader judgments for Phase 3. |
| [data/reader_times.csv](data/reader_times.csv) | Review time per reader and article, in minutes. |
| [data/runtime_logs.csv](data/runtime_logs.csv) | Model runtime per run, in seconds. |
| [data/evidence_audit.csv](data/evidence_audit.csv) | Evidence assessments for 150 audited judgments. |
| [code/analyze.py](code/analyze.py) | Reproduces the main study results and evidence audit counts. |
| [code/anchoring.py](code/anchoring.py) | Checks the stability of the exploratory anchoring estimates. |
| [code/supportive_gee.R](code/supportive_gee.R) | Fits generalized estimating equation models. |
| [code/mixed_effects.R](code/mixed_effects.R) | Runs the mixed-effects sensitivity analyses. |
