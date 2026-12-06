# Predicting Spotify Track Skips: Audio Features vs. Listening Context
**DS 8002 – Machine Learning Project** · Impana Varadaraju · Maheshwar Dhongadi Rajendra Sha

Predict whether a track is skipped (`skip_2`) and measure how much **listening context** and
**in-session history** improve prediction over **intrinsic audio features** alone.

## Research questions
1. **Main:** How much do context + history features improve skip prediction vs. audio only?
2. **RQ1:** How does the gap between parametric (LogReg, LDA) and nonparametric (kNN, Tree) models change with training-set size?
3. **RQ2:** Does PCA on correlated audio features cost kNN (and LogReg) predictive performance?

## Project structure
```
spotify-skip-prediction/
├── README.md              <- you are here
├── TEAM_PLAN.md           <- who does what + timeline + report outline
├── config.py              <- column lists, grids, seeds  (edit here if columns differ)
├── requirements.txt
├── data/                  <- put data_final.csv here
├── src/
│   ├── data.py            <- loading, leakage-safe features, session split
│   ├── pipelines.py       <- preprocessing + models
│   ├── experiments.py     <- EDA, main experiment, learning curves, PCA, complexity
│   └── common.py          <- shared setup for all scripts
├── scripts/               <- run these, in order
│   ├── 00_inspect_data.py
│   ├── 01_eda.py
│   ├── 02_main_experiment.py
│   ├── 03_learning_curves.py
│   ├── 04_pca_experiment.py
│   ├── 05_complexity_curves.py
│   └── run_all.py
├── results/               <- outputs: results/<fast|full>/{figures,tables,models}
└── .vscode/               <- ready-made Run/Debug configurations
```

## Setup in VS Code
1. **Open the folder:** `File → Open Folder…` → `spotify-skip-prediction`.
2. Install the **Python** extension (Microsoft) if you don't have it.
3. Open the terminal (`Ctrl+`` ` ``) and create an environment:
   ```bash
   python -m venv .venv
   # macOS/Linux:   source .venv/bin/activate
   # Windows:       .venv\Scripts\activate
   pip install -r requirements.txt
   ```
4. `Ctrl+Shift+P → Python: Select Interpreter` → choose `.venv`.
5. Download `data_final.csv` from  
   <https://www.kaggle.com/datasets/himanshunakrani/spotify-data-final>  
   and save it as `data/data_final.csv`.

## Run it
```bash
python scripts/00_inspect_data.py          # ALWAYS first: shows how every column is classified
python scripts/run_all.py --fast           # quick sanity run on 1,500 sessions (minutes)
python scripts/run_all.py                  # full run (can take a while because of kNN)
```
Or run steps individually (steps 03 and 04 need step 02 first):
```bash
python scripts/02_main_experiment.py
python scripts/03_learning_curves.py
```
In VS Code you can also use **Run and Debug (Ctrl+Shift+D)** and pick a ready-made configuration.
Add `--data path/to/file.csv` to any script to use a different file location.

## What each step produces (→ goes in your report)
| Script | Outputs in `results/full/` | Used for |
|---|---|---|
| `01_eda.py` | `eda_skip_rates.png`, `eda_audio_correlation.png`, top correlated pairs | Data section, motivates PCA |
| `02_main_experiment.py` | `main_results.csv`, `main_test_auc_by_featureset.png`, `main_test_acc_by_featureset.png` | Main question, baselines |
| `03_learning_curves.py` | `learning_curves_*.png/csv`, `param_vs_nonparam_gap.png`, `gap_vs_sample_size.csv` | RQ1 |
| `04_pca_experiment.py` | `pca_performance_*.png`, `pca_results.csv`, `pca_explained_variance.png` | RQ2 |
| `05_complexity_curves.py` | `complexity_curves.png`, `complexity_Tree.csv`, `complexity_kNN.csv` | Train/test error plots |

## Methodology (matches the proposal)
- **Target:** `skip_2`.
- **Leakage control:** columns describing the *current* track's outcome (`skip_1`, `skip_3`, `not_skipped`,
  seek counts, `reason_end`) are excluded automatically (regex list in `config.py`). History features
  (`prev_skip`, `prev2_skip`, `n_prev_skips`, `prev_skip_rate`, `last3_skip_rate`) use only **earlier** tracks
  in the same session. Unrecognised columns are *not* used by default.
- **Split:** 80% of **sessions** for development (5-fold `GroupKFold` tuning), 20% held-out test used once.
  No session appears in both.
- **Baselines:** majority class; repeat previous track's outcome.
- **Models:** Logistic Regression, LDA, k-NN, Decision Tree (scikit-learn pipelines with imputation, scaling, one-hot).
- **Feature sets:** audio / context / history / all.
- **Metrics:** accuracy and ROC-AUC. Learning curves repeat random session subsamples with fixed seeds and report mean ± SD.
- **Caveat to mention in your report:** learning curves reuse hyper-parameters tuned on the full development set.

## Troubleshooting
- **`KeyError: Required column 'session_id'`** → the CSV uses other names; edit `TARGET` / `SESSION` / `POSITION` in `config.py`.
- **Few features detected** → run `00_inspect_data.py`, check the *UNASSIGNED* list, add legitimate pre-play columns to
  `AUDIO_CANDIDATES` or `CONTEXT_CANDIDATES`.
- **Too slow** → in `config.py` reduce `LC_REPEATS`, shrink `LC_FEATURE_SETS`, or trim the kNN grid.
- **`ModuleNotFoundError: config`** → run scripts from the project root folder (the one containing `config.py`).
- **`Missing best_models.joblib`** → run `02_main_experiment.py` first with the same `--fast` setting.

## References
1. Brost, Mehrotra & Jehan (2019). *The Music Streaming Sessions Dataset.* WWW 2019.
2. Adapa (2019). *Sequential modeling of sessions using recurrent neural networks for skip prediction.* arXiv:1904.10273.
3. Hastie, Tibshirani & Friedman (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
