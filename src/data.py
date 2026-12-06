"""Loading, leakage-safe feature engineering, feature groups, session split."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import config as cfg

_TRUE = {"true", "t", "1", "yes"}
_FALSE = {"false", "f", "0", "no"}


def _coerce_bool_like(df):
    """Turn True/False (bool or string) columns into 0/1 ints."""
    for c in df.columns:
        s = df[c]
        if s.dtype == bool:
            df[c] = s.astype(int)
        elif not pd.api.types.is_numeric_dtype(s):
            vals = set(s.dropna().astype(str).str.lower().unique())
            if vals and vals <= (_TRUE | _FALSE):
                df[c] = s.astype(str).str.lower().map(
                    lambda v: 1 if v in _TRUE else (0 if v in _FALSE else np.nan))
    return df


def load_raw(path=None, fast=False):
    path = Path(path or cfg.DATA_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}.\nDownload data_final.csv from Kaggle "
            "(himanshunakrani/spotify-data-final) and put it in the data/ folder, "
            "or pass --data /path/to/file.csv")
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    for c in (cfg.TARGET, cfg.SESSION):
        if c not in df.columns:
            raise KeyError(f"Required column '{c}' not found. Columns are: {list(df.columns)}\n"
                           "Edit TARGET / SESSION in config.py.")
    df = _coerce_bool_like(df)
    df = df.dropna(subset=[cfg.TARGET])
    df[cfg.TARGET] = df[cfg.TARGET].astype(int)

    if fast:
        ids = pd.Series(df[cfg.SESSION].unique())
        keep = ids.sample(min(cfg.FAST_N_SESSIONS, len(ids)), random_state=cfg.SEED)
        df = df[df[cfg.SESSION].isin(keep)]

    if cfg.POSITION not in df.columns:
        df[cfg.POSITION] = df.groupby(cfg.SESSION).cumcount() + 1
    return df.sort_values([cfg.SESSION, cfg.POSITION]).reset_index(drop=True)


def engineer(df):
    """History features use ONLY earlier tracks of the same session (shift >= 1)."""
    df = df.copy()
    if "date" in df.columns:
        df["weekday"] = pd.to_datetime(df["date"], errors="coerce").dt.dayofweek

    g = df.groupby(cfg.SESSION)[cfg.TARGET]
    df["prev_skip_raw"] = g.shift(1)                       # NaN on the first track
    df["prev_skip"] = df["prev_skip_raw"].fillna(0)
    df["prev2_skip"] = g.shift(2).fillna(0)
    df["n_prev_tracks"] = g.cumcount()
    df["n_prev_skips"] = g.cumsum() - df[cfg.TARGET]       # excludes current row
    df["prev_skip_rate"] = (df["n_prev_skips"] /
                            df["n_prev_tracks"].replace(0, np.nan)).fillna(0)
    df["last3_skip_rate"] = g.transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()).fillna(0)
    df["is_first_track"] = (df["n_prev_tracks"] == 0).astype(int)

    # categorical-by-nature columns -> strings so they get one-hot encoded
    for c in cfg.FORCE_CATEGORICAL:
        if c in df.columns:
            df[c] = df[c].fillna("missing").astype(str)
    return df


def get_feature_sets(df):
    """Return ({name: [cols]}, report-dict). Unknown columns are NOT used (safe default)."""
    leaky = [c for c in df.columns if c != cfg.TARGET and
             any(re.search(p, c) for p in cfg.LEAKY_PATTERNS)]
    ok = lambda cands: [c for c in dict.fromkeys(cands)
                        if c in df.columns and c not in leaky and c != cfg.TARGET]
    audio = ok(cfg.AUDIO_CANDIDATES)
    ctx = ok(cfg.CONTEXT_CANDIDATES)
    hist = ok(cfg.HISTORY_COLS)
    fs = {"audio": audio, "context": ctx, "history": hist, "all": audio + ctx + hist}
    assert not set(sum(fs.values(), [])) & set(leaky), "Leaky column slipped in!"

    helper = ["prev_skip_raw", "n_prev_tracks"]
    used = set(audio + ctx + hist)
    unassigned = [c for c in df.columns if c not in used and c not in leaky
                  and c not in cfg.ID_COLS and c != cfg.TARGET and c not in helper]
    report = dict(leaky=leaky, unassigned=unassigned)
    return fs, report


def split_by_session(df):
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg.TEST_SIZE, random_state=cfg.SEED)
    dev_idx, te_idx = next(gss.split(df, groups=df[cfg.SESSION]))
    dev = df.iloc[dev_idx].reset_index(drop=True)
    test = df.iloc[te_idx].reset_index(drop=True)
    assert not set(dev[cfg.SESSION]) & set(test[cfg.SESSION]), "Session overlap!"
    return dev, test
