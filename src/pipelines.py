#Preprocessing + model definitions
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config as cfg

PARAMETRIC = ["LogReg", "LDA"]
NONPARAMETRIC = ["kNN", "Tree"]

FACTORIES = {
    "LogReg": lambda: LogisticRegression(max_iter=2000),
    "LDA": lambda: LinearDiscriminantAnalysis(solver="lsqr"),
    "kNN": lambda: KNeighborsClassifier(n_jobs=-1),
    "Tree": lambda: DecisionTreeClassifier(random_state=cfg.SEED),
}
MODELS = {name: (FACTORIES[name], cfg.GRIDS[name]) for name in FACTORIES}


def split_cols(df, cols):
    cat = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in cols if c not in cat]
    return num, cat


def make_pre(df, cols):
    num, cat = split_cols(df, cols)
    parts = []
    if num:
        parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("sc", StandardScaler())]), num))
    if cat:
        parts.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]), cat))
    return ColumnTransformer(parts)


def score(est, X, y):
    """Return (accuracy, roc_auc) using predicted probabilities."""
    p = est.predict_proba(X)[:, 1]
    return accuracy_score(y, p >= 0.5), roc_auc_score(y, p)

def prob_metrics(y, p):
    """Probability-quality metrics (lower is better): log loss and Brier score."""
    return dict(test_logloss=log_loss(y, p, labels=[0, 1]),
                test_brier=brier_score_loss(y, p))
