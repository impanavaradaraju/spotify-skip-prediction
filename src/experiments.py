#All experiments. Each function takes `ctx` (see src/common.py) and writes CSVs + PNGs."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, GroupKFold, cross_validate,
                                     validation_curve)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config as cfg
from src.pipelines import (MODELS, NONPARAMETRIC, PARAMETRIC, make_pre, prob_metrics,
                           score, split_cols)

TARGET, SESSION = cfg.TARGET, cfg.SESSION


def _save(fig_path):
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"  saved {fig_path}")


# ----------------------------------------------------------------------------
# EDA
# ----------------------------------------------------------------------------
def eda(ctx):
    df = ctx.df
    print("\n== EDA ==")
    # class balance + skip rate by position / hour / previous outcome
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    df.groupby(cfg.POSITION)[TARGET].mean().plot(marker="o", ax=ax[0])
    ax[0].set_title("Skip rate by session position"); ax[0].set_ylabel("P(skip_2)")
    if "hour_of_day" in df:
        df.groupby("hour_of_day")[TARGET].mean().plot(marker="o", ax=ax[1])
        ax[1].set_title("Skip rate by hour of day")
    d = df[df.prev_skip_raw.notna()]
    d.groupby("prev_skip_raw")[TARGET].mean().plot.bar(ax=ax[2], rot=0)
    ax[2].set_title("Skip rate given previous track outcome")
    ax[2].set_xlabel("previous track skipped (0/1)")
    _save(ctx.fig / "eda_skip_rates.png")

    # skip rate by categorical context columns (if present)
    cats = [c for c in ["context_type", "hist_user_behavior_reason_start", "reason_start",
                        "premium", "hist_user_behavior_is_shuffle", "shuffle"] if c in df]
    if cats:
        fig, axes = plt.subplots(1, len(cats), figsize=(4.5 * len(cats), 4), squeeze=False)
        for a, c in zip(axes[0], cats):
            df.groupby(c)[TARGET].mean().sort_values().plot.barh(ax=a)
            a.set_title(f"Skip rate by {c}", fontsize=9)
        _save(ctx.fig / "eda_skip_by_context.png")

    # audio correlation heatmap
    num, _ = split_cols(df, ctx.fs["audio"])
    corr = df[num].corr()
    corr.to_csv(ctx.tab / "audio_correlation.csv")
    plt.figure(figsize=(9, 7.5))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(num)), num, rotation=90, fontsize=6)
    plt.yticks(range(len(num)), num, fontsize=6)
    plt.colorbar(); plt.title("Audio feature correlations")
    _save(ctx.fig / "eda_audio_correlation.png")

    # most correlated audio pairs (motivates PCA)
    pairs = (corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
             .rename("corr").reset_index())
    pairs["abs"] = pairs["corr"].abs()
    pairs.sort_values("abs", ascending=False).head(15).to_csv(
        ctx.tab / "audio_top_correlated_pairs.csv", index=False)


# ----------------------------------------------------------------------------
# MAIN EXPERIMENT: baselines + 4 models x 4 feature sets
# ----------------------------------------------------------------------------
def run_main(ctx):
    dev, test, fs = ctx.dev, ctx.test, ctx.fs
    y_dev, y_te = dev[TARGET].values, test[TARGET].values
    groups = dev[SESSION].values
    cv = GroupKFold(n_splits=cfg.N_FOLDS)
    rows, best = [], {}
    print("\n== MAIN EXPERIMENT ==")

    maj = int(round(y_dev.mean()))
    p_maj = np.full(len(y_te), y_dev.mean())          # constant probability
    rows.append(dict(feature_set="-", model="Majority", cv_auc=np.nan,
                     test_acc=accuracy_score(y_te, np.full_like(y_te, maj)),
                     test_auc=0.5, **prob_metrics(y_te, p_maj), best_params=""))
    prev = test["prev_skip_raw"].fillna(maj).values
    # probabilistic version: P(skip | previous outcome), estimated on DEV only
    rate = dev.groupby(dev["prev_skip_raw"].fillna(-1))[TARGET].mean()
    p_prev = test["prev_skip_raw"].fillna(-1).map(rate).values
    rows.append(dict(feature_set="-", model="PrevTrackOutcome", cv_auc=np.nan,
                     test_acc=accuracy_score(y_te, prev),
                     test_auc=roc_auc_score(y_te, prev),
                     **prob_metrics(y_te, p_prev), best_params=""))
    
    for fname, cols in fs.items():
        for mname, (factory, grid) in MODELS.items():
            print(f"  tuning {mname:7s} on '{fname}' ...", flush=True)
            pipe = Pipeline([("pre", make_pre(dev, cols)), ("clf", factory())])
            gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
            gs.fit(dev[cols], y_dev, groups=groups)
            best[(fname, mname)] = gs.best_estimator_
            acc, auc = score(gs.best_estimator_, test[cols], y_te)  # test used ONCE
            p = gs.best_estimator_.predict_proba(test[cols])[:, 1]
            rows.append(dict(feature_set=fname, model=mname, cv_auc=gs.best_score_,
                             test_acc=acc, test_auc=auc, **prob_metrics(y_te, p),
                             best_params=str(gs.best_params_)))
    res = pd.DataFrame(rows)
    res.to_csv(ctx.tab / "main_results.csv", index=False)
    joblib.dump(best, ctx.mod / "best_models.joblib")
    print("\n", res.round(4).to_string(index=False))

    for metric, label in [("test_auc", "Test ROC-AUC"), ("test_acc", "Test accuracy")]:
        piv = (res[res.feature_set != "-"].pivot(index="feature_set", columns="model",
                                                  values=metric)
               .loc[["audio", "context", "history", "all"]])
        piv.plot.bar(figsize=(8, 4.5), rot=0)
        plt.ylabel(label)
        if metric == "test_auc":
            plt.axhline(0.5, color="grey", ls="--", lw=1); plt.ylim(0.45, None)
        else:
            plt.axhline(max(1 - y_te.mean(), y_te.mean()), color="grey", ls="--", lw=1)
        plt.title(f"{label} by feature set (held-out sessions)")
        _save(ctx.fig / f"main_{metric}_by_featureset.png")
    ctx.best = best
    return best


# ----------------------------------------------------------------------------
# LEARNING CURVES: parametric vs nonparametric gap vs training size
# ----------------------------------------------------------------------------
def learning_curves(ctx):
    dev, fs, best = ctx.dev, ctx.fs, ctx.best
    fsets = cfg.LC_FEATURE_SETS
    fracs = cfg.LC_FRACS_FAST if ctx.fast else cfg.LC_FRACS
    repeats = cfg.LC_REPEATS_FAST if ctx.fast else cfg.LC_REPEATS
    y, groups = dev[TARGET].values, dev[SESSION].values
    rows = []
    print("\n== LEARNING CURVES ==")
    for fname in fsets:
        X = dev[fs[fname]]
        for mname in MODELS:
            est = best[(fname, mname)]
            for rep in range(repeats):
                for fold, (tr, va) in enumerate(GroupKFold(cfg.N_FOLDS).split(X, y, groups)):
                    rng = np.random.default_rng(cfg.SEED + rep * 100 + fold)
                    sess = np.unique(groups[tr])
                    for f in fracs:
                        chosen = rng.choice(sess, max(5, int(len(sess) * f)), replace=False)
                        idx = tr[np.isin(groups[tr], chosen)]
                        if len(np.unique(y[idx])) < 2:
                            continue
                        m = clone(est).fit(X.iloc[idx], y[idx])
                        # training error on <=5000 random training plays (kNN scoring
                        # on ~100k training rows is O(n^2) and made the full run stall)
                        sub = idx if len(idx) <= 5000 else rng.choice(idx, 5000, replace=False)
                        tr_acc, tr_auc = score(m, X.iloc[sub], y[sub])
                        va_acc, va_auc = score(m, X.iloc[va], y[va])
                        rows.append(dict(feature_set=fname, model=mname, frac=f,
                                         n_train=len(idx), rep=rep, fold=fold,
                                         train_acc=tr_acc, val_acc=va_acc,
                                         train_auc=tr_auc, val_auc=va_auc))
        print(f"  done '{fname}'", flush=True)
    lc = pd.DataFrame(rows)
    lc.to_csv(ctx.tab / "learning_curves_raw.csv", index=False)
    agg = (lc.groupby(["feature_set", "model", "frac"])
             .agg(n_train=("n_train", "mean"),
                  val_auc=("val_auc", "mean"), val_auc_sd=("val_auc", "std"),
                  val_acc=("val_acc", "mean"), val_acc_sd=("val_acc", "std"),
                  train_acc=("train_acc", "mean"), train_auc=("train_auc", "mean"))
             .reset_index())
    agg.to_csv(ctx.tab / "learning_curves_summary.csv", index=False)

    for metric, sd, label in [("val_auc", "val_auc_sd", "Validation ROC-AUC"),
                              ("val_acc", "val_acc_sd", "Validation accuracy")]:
        fig, axes = plt.subplots(1, len(fsets), figsize=(5.2 * len(fsets), 4), sharey=True,
                                 squeeze=False)
        for ax, fname in zip(axes[0], fsets):
            for mname in MODELS:
                d = agg[(agg.feature_set == fname) & (agg.model == mname)]
                ax.errorbar(d.n_train, d[metric], yerr=d[sd].fillna(0),
                            ls="-" if mname in PARAMETRIC else "--",
                            marker="o", ms=3, capsize=2, label=mname)
            ax.set_xscale("log"); ax.set_title(f"features: {fname}")
            ax.set_xlabel("training plays (log scale)")
        axes[0][0].set_ylabel(label); axes[0][0].legend()
        _save(ctx.fig / f"learning_curves_{metric}.png")

    # train vs validation accuracy (overfitting view)
    fig, axes = plt.subplots(1, len(MODELS), figsize=(4.5 * len(MODELS), 3.8), sharey=True)
    d_all = agg[agg.feature_set == "all"] if "all" in fsets else agg
    for ax, mname in zip(axes, MODELS):
        d = d_all[d_all.model == mname]
        ax.plot(d.n_train, 1 - d.train_acc, marker="o", label="train error")
        ax.plot(d.n_train, 1 - d.val_acc, marker="o", label="validation error")
        ax.set_xscale("log"); ax.set_title(mname); ax.set_xlabel("training plays")
    axes[0].set_ylabel("error rate"); axes[0].legend()
    _save(ctx.fig / "learning_curves_train_vs_val_error.png")

    # parametric vs nonparametric gap
    plt.figure(figsize=(6, 4)); gap_rows = []
    for fname in fsets:
        d = agg[agg.feature_set == fname]
        par = d[d.model.isin(PARAMETRIC)].groupby("frac").agg(a=("val_auc", "mean"),
                                                              n=("n_train", "mean"))
        non = d[d.model.isin(NONPARAMETRIC)].groupby("frac").val_auc.mean()
        gap = non - par.a
        plt.plot(par.n, gap, marker="o", label=fname)
        gap_rows += [dict(feature_set=fname, frac=f, n_train=n, gap_auc=g)
                     for f, n, g in zip(par.index, par.n, gap)]
    plt.axhline(0, color="grey", ls="--", lw=1)
    plt.xscale("log"); plt.xlabel("training plays (log scale)")
    plt.ylabel("AUC gap (nonparametric - parametric)")
    plt.title("Does the gap change with sample size?"); plt.legend()
    _save(ctx.fig / "param_vs_nonparam_gap.png")
    pd.DataFrame(gap_rows).to_csv(ctx.tab / "gap_vs_sample_size.csv", index=False)


# ----------------------------------------------------------------------------
# PCA on audio features (LogReg and kNN)
# ----------------------------------------------------------------------------
def pca_experiment(ctx):
    dev, fs, best = ctx.dev, ctx.fs, ctx.best
    y, groups = dev[TARGET].values, dev[SESSION].values
    num_cols, _ = split_cols(dev, fs["audio"])
    print("\n== PCA ==  numeric audio columns:", len(num_cols))
    Xn = dev[num_cols]
    k = best[("audio", "kNN")].get_params()["clf__n_neighbors"]
    C = best[("audio", "LogReg")].get_params()["clf__C"]
    pre = lambda: Pipeline([("imp", SimpleImputer(strategy="median")),
                            ("sc", StandardScaler())])

    evr = Pipeline([("pre", pre()), ("pca", PCA())]).fit(Xn).named_steps["pca"].explained_variance_ratio_
    pd.DataFrame({"component": range(1, len(evr) + 1), "explained_var": evr,
                  "cumulative": np.cumsum(evr)}).to_csv(ctx.tab / "pca_explained_variance.csv",
                                                        index=False)
    plt.figure(figsize=(5.5, 4))
    plt.plot(range(1, len(evr) + 1), np.cumsum(evr), marker="o", ms=3)
    plt.axhline(0.95, color="grey", ls="--"); plt.xlabel("# components")
    plt.ylabel("Cumulative explained variance"); plt.title("PCA on audio features")
    _save(ctx.fig / "pca_explained_variance.png")

    n_list = [n for n in cfg.PCA_COMPONENTS if n < len(num_cols)] + [None]
    rows = []
    for mname, clf in [("LogReg", lambda: LogisticRegression(C=C, max_iter=2000)),
                       ("kNN", lambda: KNeighborsClassifier(n_neighbors=k, n_jobs=-1))]:
        for n in n_list:
            steps = [("pre", pre())]
            if n is not None:
                steps.append(("pca", PCA(n_components=n, random_state=cfg.SEED)))
            r = cross_validate(Pipeline(steps + [("clf", clf())]), Xn, y, groups=groups,
                               cv=GroupKFold(cfg.N_FOLDS),
                               scoring=["accuracy", "roc_auc"], n_jobs=-1)
            rows.append(dict(model=mname, n_components=n if n else len(num_cols),
                             pca=n is not None,
                             auc=r["test_roc_auc"].mean(), auc_sd=r["test_roc_auc"].std(),
                             acc=r["test_accuracy"].mean(), acc_sd=r["test_accuracy"].std()))
            print(f"  {mname} n={n}: AUC={rows[-1]['auc']:.4f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(ctx.tab / "pca_results.csv", index=False)

    colors = {"LogReg": "C0", "kNN": "C1"}
    for metric, sd, label in [("auc", "auc_sd", "CV ROC-AUC"), ("acc", "acc_sd", "CV accuracy")]:
        plt.figure(figsize=(6, 4))
        for m in ["LogReg", "kNN"]:
            d = res[(res.model == m) & res.pca]
            plt.errorbar(d.n_components, d[metric], yerr=d[sd], marker="o", capsize=2,
                         color=colors[m], label=f"{m} + PCA")
            plt.axhline(res[(res.model == m) & ~res.pca][metric].iloc[0], ls="--", lw=1,
                        color=colors[m], label=f"{m} no PCA")
        plt.xlabel("# principal components"); plt.ylabel(f"{label} (audio only)")
        plt.legend(fontsize=8); plt.title("Does PCA hurt or help?")
        _save(ctx.fig / f"pca_performance_{metric}.png")


# ----------------------------------------------------------------------------
# COMPLEXITY CURVES: train vs validation error for kNN (k) and Tree (depth)
# ----------------------------------------------------------------------------
def complexity_curves(ctx):
    dev, fs = ctx.dev, ctx.fs
    cols = fs["all"]
    y, groups = dev[TARGET].values, dev[SESSION].values
    print("\n== COMPLEXITY CURVES ==")
    specs = [("Tree", "clf__max_depth", cfg.TREE_DEPTHS,
              lambda: DecisionTreeClassifier(min_samples_leaf=20, random_state=cfg.SEED)),
             ("kNN", "clf__n_neighbors", cfg.KNN_KS,
              lambda: KNeighborsClassifier(n_jobs=-1))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # kNN prediction cost grows with n_train * n_eval, so its curve uses a random
    # subsample of sessions (same seed every run); the Tree uses the full dev set
    rng = np.random.default_rng(cfg.SEED)
    sess = dev[SESSION].unique()
    knn_sess = rng.choice(sess, min(len(sess), cfg.KNN_CURVE_SESSIONS), replace=False)
    for ax, (name, pname, vals, clf) in zip(axes, specs):
        d = dev[dev[SESSION].isin(knn_sess)] if name == "kNN" else dev
        y, groups = d[TARGET].values, d[SESSION].values
        pipe = Pipeline([("pre", make_pre(d, cols)), ("clf", clf())])
        tr, va = validation_curve(pipe, d[cols], y, param_name=pname, param_range=vals,
                                  groups=groups, cv=GroupKFold(cfg.N_FOLDS),
                                  scoring="accuracy", n_jobs=-1)
        ax.plot(vals, 1 - tr.mean(1), marker="o", label="train error")
        ax.plot(vals, 1 - va.mean(1), marker="o", label="validation error")
        ax.fill_between(vals, 1 - va.mean(1) - va.std(1), 1 - va.mean(1) + va.std(1), alpha=.2)
        ax.set_xscale("log"); ax.set_xlabel(pname.replace("clf__", ""))
        ax.set_ylabel("error rate"); ax.set_title(name); ax.legend()
        pd.DataFrame({"param": vals, "train_err": 1 - tr.mean(1), "val_err": 1 - va.mean(1),
                      "val_err_sd": va.std(1)}).to_csv(ctx.tab / f"complexity_{name}.csv",
                                                       index=False)
    _save(ctx.fig / "complexity_curves.png")


# ----------------------------------------------------------------------------
# WHERE DOES THE MODEL BEAT THE "REPEAT PREVIOUS OUTCOME" BASELINE?
# ----------------------------------------------------------------------------
def baseline_analysis(ctx):
    test, y = ctx.test, ctx.test[TARGET].values
    model = ctx.best[("all", "LogReg")]
    pred = model.predict(test[ctx.fs["all"]])
    prev = test["prev_skip_raw"]
    base = prev.fillna(round(ctx.dev[TARGET].mean())).values
    seg = np.select([prev.isna(), prev == 1], ["first track", "prev skipped"],
                    "prev not skipped")
    d = pd.DataFrame(dict(segment=seg, position=test[cfg.POSITION].values,
                          model_ok=pred == y, base_ok=base == y))
    print("\n== BASELINE ANALYSIS ==")
    by_seg = d.groupby("segment").agg(n=("model_ok", "size"),
                                      model_acc=("model_ok", "mean"),
                                      baseline_acc=("base_ok", "mean"))
    by_seg["gain"] = by_seg.model_acc - by_seg.baseline_acc
    by_seg.to_csv(ctx.tab / "baseline_by_segment.csv")
    print(by_seg.round(3))

    d["case"] = np.select([d.model_ok & ~d.base_ok, ~d.model_ok & d.base_ok],
                          ["model right, baseline wrong", "baseline right, model wrong"],
                          "both same")
    d.case.value_counts(normalize=True).to_csv(ctx.tab / "baseline_disagreements.csv")
    print(d.case.value_counts(normalize=True).round(3))

    d.groupby("position")[["model_ok", "base_ok"]].mean().plot(marker="o", figsize=(7, 4))
    plt.ylabel("Test accuracy"); plt.xlabel("Session position")
    plt.legend(["LogReg (all features)", "Repeat previous outcome"])
    plt.title("Model vs previous-track baseline by session position")
    _save(ctx.fig / "baseline_by_position.png")