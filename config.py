from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "data_final.csv"
RESULTS = ROOT / "results"

SEED = 42
TARGET = "skip_2"
SESSION = "session_id"
POSITION = "session_position"
TEST_SIZE = 0.20
N_FOLDS = 5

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

CONTEXT_CANDIDATES = [
    "session_position", "session_length", "hour_of_day", "weekday", "premium",
    "context_type", "context_switch",
    "hist_user_behavior_is_shuffle", "shuffle",
    "hist_user_behavior_reason_start", "reason_start",
    "no_pause_before_play", "short_pause_before_play", "long_pause_before_play",
    "no_pause", "short_pause", "long_pause",
]

HISTORY_COLS = ["prev_skip", "prev2_skip", "n_prev_skips", "prev_skip_rate",
                "last3_skip_rate", "is_first_track"]

LEAKY_PATTERNS = [r"^skip_1$", r"^skip_3$", r"^not_skipped$", r"seek",
                  r"reason_end"]

ID_COLS = ["session_id", "track_id", "track_id_clean", "date", "Unnamed: 0"]

FORCE_CATEGORICAL = ["context_type", "hist_user_behavior_reason_start",
                     "reason_start", "mode", "key", "time_signature"]

GRIDS = {
    "LogReg": {"clf__C": [0.01, 0.1, 1, 10]},
    "LDA":    {"clf__shrinkage": [None, "auto"]},
    "kNN":    {"clf__n_neighbors": [5, 15, 35, 75]},
    "Tree":   {"clf__max_depth": [3, 5, 8, 12, 20],
               "clf__min_samples_leaf": [20, 100]},
}

LC_FEATURE_SETS = ["audio", "all"]
LC_FRACS = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
LC_REPEATS = 2
LC_FRACS_FAST = [0.05, 0.1, 0.25, 0.5, 1.0]
LC_REPEATS_FAST = 1

PCA_COMPONENTS = [2, 3, 5, 8, 12, 16, 24]

TREE_DEPTHS = [1, 2, 3, 5, 8, 12, 16, 24]
KNN_KS = [1, 3, 5, 15, 35, 75, 150]
KNN_CURVE_SESSIONS = 3000

FAST_N_SESSIONS = 1500
