"""Data, models and risk calculations."""
import io, zipfile, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 2026
RAW = Path(__file__).parent / "data" / "raw" / "SouthGermanCredit.asc"
URL = "https://archive.ics.uci.edu/static/public/573/south+german+credit+update.zip"
NAMES = dict(zip(
    "laufkont laufzeit moral verw hoehe sparkont beszeit rate famges buerge wohnzeit verm alter weitkred wohn bishkred beruf pers telef gastarb kredit".split(),
    "checking_status duration_months credit_history purpose amount savings employment_duration installment_rate personal_status_sex guarantor residence_time property age other_plans housing existing_credits job dependents telephone foreign_worker kredit".split()))
NUMERIC = ["duration_months", "amount", "age"]
SENSITIVE = ["personal_status_sex", "foreign_worker"]  # audited, never model inputs
FEATURES = [c for c in NAMES.values() if c not in SENSITIVE + ["kredit"]]


def synthetic(n=1000):
    """Made-up demo data, used only if the real file cannot be obtained."""
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame({c: rng.integers(1, 5, n) for c in NAMES.values()})
    df["duration_months"] = rng.integers(6, 61, n)
    df["amount"] = rng.lognormal(7.8, .7, n).round()
    df["age"] = rng.integers(19, 70, n)
    z = .04 * df.duration_months - .5 * df.checking_status + rng.normal(0, 1, n)
    df["kredit"] = (z < np.quantile(z, .7)).astype(int)
    return df


def clean(df):
    df = df.rename(columns=NAMES)
    missing = set(FEATURES + ["kredit"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    df = df.drop_duplicates()
    df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["kredit", "amount"])
    if not set(df.kredit) == {0, 1}:
        raise ValueError("kredit must contain both 0 (bad) and 1 (good).")
    df = df.fillna(df.median()).reset_index(drop=True)
    df["default"] = (df.kredit == 0).astype(int)
    df["customer_id"] = [f"C{i:05d}" for i in range(len(df))]
    return df


def load():
    try:
        if not RAW.exists():
            blob = urllib.request.urlopen(URL, timeout=30).read()
            RAW.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                RAW.write_bytes(z.read("SouthGermanCredit.asc"))
        return clean(pd.read_csv(RAW, sep=r"\s+")), "UCI South German Credit (1973-75)"
    except Exception as err:
        return clean(synthetic()), f"SYNTHETIC demo data, not real customers ({err})"


def pipeline(model):
    cats = [c for c in FEATURES if c not in NUMERIC]
    prep = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cats)])
    return Pipeline([("prep", prep), ("model", model)])


def train(df):
    """Pick by cross-validated ROC-AUC on the training split; report on the held-out test split."""
    X, y = df[FEATURES], df["default"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    candidates = {
        "Logistic regression": LogisticRegression(max_iter=2000),
        "Decision tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=SEED),
        "Random forest": RandomForestClassifier(300, min_samples_leaf=5, random_state=SEED),
        "Gradient boosting": GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=SEED),
    }
    models, rows, probs = {}, [], {}
    for name, est in candidates.items():
        pipe = pipeline(est)
        cv_auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc").mean()
        models[name] = pipe.fit(Xtr, ytr)
        p = probs[name] = pipe.predict_proba(Xte)[:, 1]
        pred = p >= .5
        rows.append({"model": name, "cv_roc_auc": cv_auc, "roc_auc": roc_auc_score(yte, p),
                     "pr_auc": average_precision_score(yte, p), "accuracy": accuracy_score(yte, pred),
                     "precision": precision_score(yte, pred, zero_division=0),
                     "recall": recall_score(yte, pred), "f1": f1_score(yte, pred)})
    metrics = pd.DataFrame(rows).set_index("model")
    best = metrics.cv_roc_auc.idxmax()
    # out-of-fold scores: no customer is scored by a model that saw their outcome
    pd_all = cross_val_predict(pipeline(candidates[best]), X, y, cv=cv, method="predict_proba")[:, 1]
    return {"models": models, "metrics": metrics, "best": best, "y_test": yte,
            "probs": probs, "pd": pd_all}


def category(p, low=.2, high=.5):
    return np.where(p >= high, "High", np.where(p >= low, "Medium", "Low"))


def expected_loss(p, ead, lgd):
    return p * lgd * ead


def explain(model, row, reference):
    """PD change versus swapping each input for the portfolio's typical value."""
    typical = reference[FEATURES].mode().iloc[0]
    typical[NUMERIC] = reference[NUMERIC].median()
    base = model.predict_proba(row[FEATURES])[0, 1]
    out = {}
    for f in FEATURES:
        alt = row[FEATURES].copy()
        alt[f] = typical[f]
        out[f] = base - model.predict_proba(alt)[0, 1]
    return pd.Series(out).sort_values(key=abs, ascending=False)
