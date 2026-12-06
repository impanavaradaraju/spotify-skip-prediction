"""Shared setup for every script: args, data prep, output folders, saved models."""
import argparse
from types import SimpleNamespace

import joblib

import config as cfg
from src.data import engineer, get_feature_sets, load_raw, split_by_session


def get_args(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--data", default=None, help="path to data_final.csv")
    ap.add_argument("--fast", action="store_true",
                    help="small subset + fewer repeats (quick sanity check)")
    return ap.parse_args()


def prepare(args, need_best=False):
    df = engineer(load_raw(args.data, args.fast))
    fs, report = get_feature_sets(df)
    dev, test = split_by_session(df)
    out = cfg.RESULTS / ("fast" if args.fast else "full")
    fig, tab, mod = out / "figures", out / "tables", out / "models"
    for d in (fig, tab, mod):
        d.mkdir(parents=True, exist_ok=True)
    ctx = SimpleNamespace(df=df, dev=dev, test=test, fs=fs, report=report,
                          fast=args.fast, out=out, fig=fig, tab=tab, mod=mod, best=None)
    print(f"[data] plays={len(df)} sessions={df[cfg.SESSION].nunique()} "
          f"skip rate={df[cfg.TARGET].mean():.3f} | dev={len(dev)} test={len(test)}")
    print("[features] " + ", ".join(f"{k}={len(v)}" for k, v in fs.items()))
    if need_best:
        path = mod / "best_models.joblib"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run scripts/02_main_experiment.py first "
                             f"(same --fast setting).")
        ctx.best = joblib.load(path)
    return ctx
