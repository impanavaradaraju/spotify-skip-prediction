# Predicting Spotify Track Skips: Audio Features vs. Listening Context
**DS 8002 – Machine Learning Project** · Impana Varadaraju · Maheshwar Dhongadi Rajendra Sha

Predict whether a track is skipped (`skip_2`) and measure how much **listening context** and
**in-session history** improve prediction over **intrinsic audio features** alone.

## Research questions
1. **Main:** How much do context + history features improve skip prediction vs. audio only?
2. **RQ1:** How does the gap between parametric (LogReg, LDA) and nonparametric (kNN, Tree) models change with training-set size?
3. **RQ2:** Does projecting the correlated audio features onto their leading principal components reduce the predictive performance of kNN (and LogReg) compared with using all audio features?

## Project structure
```
spotify-skip-prediction/
├── README.md              <- you are here
├── TEAM_PLAN.md           <- division of work + timeline + report outline
├── config.py              <- column lists, grids, seed, experiment settings
├── requirements.txt
├── data/                  <- put data_final.csv here (not in git)
├── src/
│   ├── data.py            <- loading, leakage-safe features, session split
│   ├── pipelines.py       <- preprocessing, models, metrics
│   ├── experiments.py     <- EDA, main experiment, learning curves, PCA, complexity, baseline analysis
│   └── common.py          <- shared setup for all scripts
├── scripts/               <- run these, in order
│   ├── 00_inspect_data.py
│   ├── 01_eda.py
│   ├── 02_main_experiment.py
│   ├── 03_learning_curves.py
│   ├── 04_pca_experiment.py
│   ├── 05_complexity_curves.py
│   ├── 06_baseline_analysis.py
│   └── run_all.py
├── results/               <- outputs: results/<fast|full>/{figures,tables,models}
└── .vscode/               <- ready-made Run/Debug configurations
```

## Setup
1. Open the `spotify-skip-prediction` folder (e.g. in VS Code with the Python extension).
2. Create an environment and install the requirements:
   ```bash
   python -m venv .venv
   # macOS/Linux:   source .venv/bin/activate
   # Windows:       .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   In VS Code: `Ctrl+Shift+P → Python: Select Interpreter` → choose `.venv`.
3. Download `data_final.csv` from
   <https://www.kaggle.com/datasets/himanshunakrani/spotify-data-final>
   and save it as `data/data_final.csv`.

## Run it
Run all commands from the project root (the folder containing `config.py`).
```bash
python scripts/00_inspect_data.py          # first: shows how every column is classified
python scripts/run_all.py --fast           # quick sanity run on 1,500 sessions (~5 min)
python scripts/run_all.py                  # full run, reproduces all reported results (~2.5 h)
```
Or run steps individually. Steps 03, 04 and 06 load the models saved by step 02, so run 02 first
(with the same `--fast` setting):
```bash
python scripts/02_main_experiment.py
python scripts/06_baseline_analysis.py
```
Command-line arguments (all scripts):
- `--fast`: use a random subset of 1,500 sessions and fewer repeats; outputs go to `results/fast/`.
- `--data path/to/file.csv`: use a different data location.

In VS Code you can also use **Run and Debug (Ctrl+Shift+D)** and pick a ready-made configuration.

## Environment and reproducibility
- **Python:** 3.11 or later is required; the results were produced with **Python 3.13.7**.
- **Libraries (tested versions):** numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, matplotlib 3.11.2,
  joblib 1.6.0. `requirements.txt` lists the minimum versions.
- **Random seed:** all randomness (session split, CV subsampling, trees, PCA) uses `SEED = 42` in
  `config.py`. Re-running the full pipeline reproduces every reported AUC and accuracy value exactly.
- **Outputs:** `results/full/` for the full run, `results/fast/` for `--fast`. Results are not
  committed to git; regenerate them with the commands above.

## Runtime (full data, 8-thread laptop)
| Step | Approx. time | Notes |
|---|---|---|
| `00`, `01` | < 1 min | |
| `02_main_experiment.py` | ~15 min | 16 grid searches × 5 grouped CV folds |
| `03_learning_curves.py` | **~2 h** | most expensive; k-NN prediction cost grows with training size |
| `04_pca_experiment.py` | ~15 min | |
| `05_complexity_curves.py` | ~5 min | k-NN curve uses 3,000 sessions (`KNN_CURVE_SESSIONS`) |
| `06_baseline_analysis.py` | ~1 min | needs `02` first |
| `run_all.py --fast` | ~5 min | 1,500 sessions; use to check the setup |

To save time, lower `LC_REPEATS` or remove `"audio"` from `LC_FEATURE_SETS` in `config.py`.
For tractability, learning-curve *training* error is computed on at most 5,000 random training plays.

## What each step produces
| Script | Outputs in `results/full/` | Used for |
|---|---|---|
| `00_inspect_data.py` | `results/column_report.csv` (role of every column) | Checking the column mapping |
| `01_eda.py` | `eda_skip_rates.png`, `eda_skip_by_context.png`, `eda_audio_correlation.png`, `audio_top_correlated_pairs.csv` | Data section, motivates PCA |
| `02_main_experiment.py` | `main_results.csv` (CV AUC, test accuracy, ROC-AUC, log loss, Brier, tuned parameters), `main_test_auc_by_featureset.png`, `main_test_acc_by_featureset.png`, `models/best_models.joblib` | Main question, baselines |
| `03_learning_curves.py` | `learning_curves_*.png/csv`, `param_vs_nonparam_gap.png`, `gap_vs_sample_size.csv` | RQ1 |
| `04_pca_experiment.py` | `pca_performance_*.png`, `pca_results.csv`, `pca_explained_variance.png/csv` | RQ2 |
| `05_complexity_curves.py` | `complexity_curves.png`, `complexity_Tree.csv`, `complexity_kNN.csv` | Train/validation error vs. complexity |
| `06_baseline_analysis.py` | `baseline_by_segment.csv`, `baseline_disagreements.csv`, `baseline_by_position.png` | Where the model beats the previous-track baseline |

## Methodology
- **Target:** `skip_2`.
- **Leakage control:** columns describing the *current* track's outcome (`skip_1`, `skip_3`, `not_skipped`,
  seek counts, `reason_end`) are excluded automatically (regex list in `config.py`; the code asserts that none
  reaches a feature set). History features (`prev_skip`, `prev2_skip`, `n_prev_skips`, `prev_skip_rate`,
  `last3_skip_rate`, `is_first_track`) use only **earlier** tracks in the same session. Unrecognised columns
  are *not* used by default.
- **Split:** 80% of **sessions** for development (5-fold `GroupKFold` tuning), 20% held-out test used once.
  No session appears in both.
- **Preprocessing:** median imputation + standardisation (numeric), one-hot encoding (categorical), fitted
  inside each training fold.
- **Baselines:** majority class; repeat the previous track's outcome (for log loss/Brier:
  P(skip | previous outcome) estimated on the development set). `06_baseline_analysis.py` compares the
  tuned logistic regression with this baseline by segment and session position.
- **Models:** Logistic Regression, LDA, k-NN, Decision Tree (scikit-learn pipelines); grids in `config.py`.
- **Feature sets:** audio / context / history / all.
- **Metrics:** accuracy, ROC-AUC, log loss and Brier score (the last two evaluate predicted probabilities).
  Learning curves and PCA results report mean ± SD over folds and repeated random subsamples with fixed seeds.
- **Known limitation:** learning curves reuse hyper-parameters tuned on the full development set.

## Troubleshooting
- **`KeyError: Required column 'session_id'`** → the CSV uses other names; edit `TARGET` / `SESSION` / `POSITION` in `config.py`.
- **Few features detected** → run `00_inspect_data.py`, check the *UNASSIGNED* list, add legitimate pre-play columns to
  `AUDIO_CANDIDATES` or `CONTEXT_CANDIDATES`.
- **Too slow** → in `config.py` reduce `LC_REPEATS`, shrink `LC_FEATURE_SETS`, or trim the kNN grid.
- **`ModuleNotFoundError: config`** → run scripts from the project root folder (the one containing `config.py`).
- **`ModuleNotFoundError: joblib` (or sklearn, pandas)** → the virtual environment is not active; activate it or
  call `.venv\Scripts\python` (Windows) / `.venv/bin/python` directly.
- **`running scripts is disabled on this system` (Windows PowerShell)** → run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call `.venv\Scripts\python` directly.
- **`Missing best_models.joblib`** → run `02_main_experiment.py` first with the same `--fast` setting.

## References
1. Brost, Mehrotra & Jehan (2019). *The Music Streaming Sessions Dataset.* WWW 2019.
2. Adapa (2019). *Sequential modeling of sessions using recurrent neural networks for skip prediction.* arXiv:1904.10273.
3. Hastie, Tibshirani & Friedman (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
4. Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825–2830.
