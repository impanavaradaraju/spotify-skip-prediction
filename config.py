"""
Central configuration. If your CSV uses different column names, edit the
candidate lists below (run `python scripts/00_inspect_data.py` to see which
columns were recognised and which were left unassigned).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "data_final.csv"
RESULTS = ROOT / "results"

SEED = 42
TARGET = "skip_2"
SESSION = "session_id"
POSITION = "session_position"
TEST_SIZE = 0.20          # 20% of SESSIONS held out as final test set
N_FOLDS = 5               # grouped CV folds on the 80% development set

# ---- Track audio + metadata (both Kaggle/starter-kit naming variants listed) ----
AUDIO_CANDIDATES = [
    "acousticness", "beat_strength", "bounciness", "danceability",
    "dyn_range_mean", "energy", "flatness", "instrumentalness", "key",
    "liveness", "loudness", "mechanism", "organism", "speechiness", "tempo",
    "time_signature", "valence", "mode", "duration", "release_year",
    "us_popularity_estimate", "popularity",
    "acoustic_vector_0", "acoustic_vector_1", "acoustic_vector_2",
    "acoustic_vector_3", "acoustic_vector_4", "acoustic_vector_5",
    "acoustic_vector_6", "acoustic_vector_7",
]

# ---- Listening context (known BEFORE the track is played) ----
CONTEXT_CANDIDATES = [
    "session_position", "session_length", "hour_of_day", "weekday", "premium",
    "context_type", "context_switch",
    "hist_user_behavior_is_shuffle", "shuffle",
    "hist_user_behavior_reason_start", "reason_start",
    "no_pause_before_play", "short_pause_before_play", "long_pause_before_play",
    "no_pause", "short_pause", "long_pause",
]

# ---- History features engineered in src/data.py (past tracks only) ----
HISTORY_COLS = ["prev_skip", "prev2_skip", "n_prev_skips", "prev_skip_rate",
                "last3_skip_rate", "is_first_track"]

# ---- LEAKAGE: any column whose name matches is NEVER used as a feature ----
# These describe what happened during the CURRENT track.
LEAKY_PATTERNS = [r"^skip_1$", r"^skip_3$", r"^not_skipped$", r"seek",
                  r"reason_end"]

ID_COLS = ["session_id", "track_id", "track_id_clean", "date", "Unnamed: 0"]

# Small-integer / string columns that should be one-hot encoded, not scaled
FORCE_CATEGORICAL = ["context_type", "hist_user_behavior_reason_start",
                     "reason_start", "mode", "key", "time_signature"]

# ---- Model grids (5-fold GroupKFold, scoring = ROC-AUC) ----
GRIDS = {
    "LogReg": {"clf__C": [0.01, 0.1, 1, 10]},
    "LDA":    {"clf__shrinkage": [None, "auto"]},
    "kNN":    {"clf__n_neighbors": [5, 15, 35, 75]},
    "Tree":   {"clf__max_depth": [3, 5, 8, 12, 20],
               "clf__min_samples_leaf": [20, 100]},
}

# ---- Learning-curve settings ----
LC_FEATURE_SETS = ["audio", "all"]          # add "context", "history" if time allows
LC_FRACS = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
LC_REPEATS = 2
LC_FRACS_FAST = [0.05, 0.1, 0.25, 0.5, 1.0]
LC_REPEATS_FAST = 1

# ---- PCA settings ----
PCA_COMPONENTS = [2, 3, 5, 8, 12, 16, 24]

# ---- Complexity curves ----
TREE_DEPTHS = [1, 2, 3, 5, 8, 12, 16, 24]
KNN_KS = [1, 3, 5, 15, 35, 75, 150]
KNN_CURVE_SESSIONS = 3000   # kNN complexity curve uses this many dev sessions (speed)

FAST_N_SESSIONS = 1500    # --fast uses this many sessions
