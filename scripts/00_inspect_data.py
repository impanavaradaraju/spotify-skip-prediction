"""Step 0 - run this FIRST. Shows every column and how the project classifies it."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import config as cfg
from src.common import get_args
from src.data import engineer, get_feature_sets, load_raw

args = get_args("Inspect dataset columns")
raw = pd.read_csv(args.data or cfg.DATA_PATH, nrows=5)
print("RAW COLUMNS:", list(raw.columns), "\n")

df = engineer(load_raw(args.data, args.fast))
fs, rep = get_feature_sets(df)
print(f"Shape after loading: {df.shape}")
print(f"Sessions: {df[cfg.SESSION].nunique()} | skip_2 rate: {df[cfg.TARGET].mean():.3f}\n")
for k in ["audio", "context", "history"]:
    print(f"{k.upper():8s} ({len(fs[k])}): {fs[k]}")
print(f"\nLEAKY - excluded ({len(rep['leaky'])}): {rep['leaky']}")
print(f"UNASSIGNED - NOT used ({len(rep['unassigned'])}): {rep['unassigned']}")
print("  -> if an unassigned column is a legitimate pre-play feature, add it to "
      "AUDIO_CANDIDATES or CONTEXT_CANDIDATES in config.py\n")

out = cfg.RESULTS / "column_report.csv"
out.parent.mkdir(exist_ok=True)
info = pd.DataFrame({"dtype": df.dtypes.astype(str), "n_missing": df.isna().sum(),
                     "n_unique": df.nunique()})
def role(c):
    for k in ["audio", "context", "history"]:
        if c in fs[k]: return k
    if c in rep["leaky"]: return "LEAKY"
    if c == cfg.TARGET: return "target"
    return "unused"
info["role"] = [role(c) for c in info.index]
info.to_csv(out)
print(info.to_string())
print(f"\nSaved {out}")
