# Team plan (2 people)

Shared rules: same `config.py` and seed (42); commit small changes; never touch the test set except via `02_main_experiment.py`.

## Person A – Data, parametric models, main question
- [ ] Download data, run `00_inspect_data.py`, fix `config.py` column lists if needed
- [ ] Run `01_eda.py`; write **Data** section (skip rate, class balance, session length, correlations)
- [ ] Write the **leakage argument**: why each excluded column is excluded; how history is shifted
- [ ] Own LogReg + LDA and baselines; interpret `main_results.csv` (audio vs context vs history vs all)
- [ ] PCA + LogReg part of RQ2 (`04_pca_experiment.py`)
- [ ] Report: Intro, Data, Methods (preprocessing/leakage), Main results

## Person B – Nonparametric models, experiments
- [ ] Own kNN + Decision Tree and their grids in `config.py`
- [ ] Run `03_learning_curves.py`; interpret the parametric-vs-nonparametric gap (RQ1)
- [ ] Run `05_complexity_curves.py`; discuss bias-variance (train vs validation error)
- [ ] PCA + kNN part of RQ2; explain why PCA does/doesn't hurt kNN
- [ ] Report: Methods (models/tuning), RQ1, RQ2, Complexity analysis

## Together
- [ ] Day 1: agree on column mapping + run `--fast` end to end
- [ ] Run the **full** pipeline once (one person, share `results/full/`)
- [ ] Discussion: where methods did *not* help (e.g. PCA, nonparametric vs parametric), limitations
- [ ] Conclusion, references, proofreading, final check that figures match the text

## Suggested timeline
| Day | Goal |
|---|---|
| 1 | Setup, inspect data, `--fast` run |
| 2–3 | Each person tunes/understands their models, drafts their sections |
| 4 | Full run, collect figures/tables |
| 5 | Write results + discussion |
| 6 | Polish, proofread, submit |

## Report outline
1. Introduction & research questions
2. Data & leakage prevention
3. Methods (features, models, CV protocol, metrics)
4. Results: baselines → feature sets → learning curves (RQ1) → PCA (RQ2) → complexity curves
5. Discussion: what helped, what didn't, limitations (single sample of 10k sessions, tuning reuse in curves)
6. Conclusion
