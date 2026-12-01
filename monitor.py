"""Evaluate chronological risk decisions and persist auditable inference traces."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["utilization", "arrears"]
VERSION = "logistic-risk-v1"


def synthetic(seed=41, size=600):
    rng = np.random.default_rng(seed)
    utilization = rng.beta(2, 4, size)
    utilization[int(size * .8):] += .25
    utilization = utilization.clip(0, 1)
    arrears = rng.poisson(.7, size)
    probability = 1 / (1 + np.exp(-(-3 + 3 * utilization + 1.1 * arrears)))
    return pd.DataFrame({"id": [f"s{i:04}" for i in range(size)],
                         "day": pd.date_range("2022-01-01", periods=size, freq="D"),
                         "segment": rng.choice(["retail", "business"], size),
                         "utilization": utilization, "arrears": arrears,
                         "label": rng.binomial(1, probability)})


def prepare(data):
    data = data.copy()
    required = ["id", "day", "segment", "label", *FEATURES]
    if data.empty or data[required].isna().any().any() or data.id.duplicated().any():
        raise ValueError("Expected complete records with unique IDs")
    data["day"] = pd.to_datetime(data.day, utc=True).dt.normalize()
    if (not data.label.isin([0, 1]).all() or not data.utilization.between(0, 1).all()
            or not np.isfinite(data.arrears).all() or (data.arrears < 0).any()):
        raise ValueError("Invalid risk features or label")
    data = data.sort_values(["day", "id"]).reset_index(drop=True)
    days = data.day.unique()
    if len(days) < 10:
        raise ValueError("Provide at least ten distinct decision dates")
    v, t = days[int(.6 * len(days))], days[int(.8 * len(days))]
    return data[data.day < v], data[(data.day >= v) & (data.day < t)], data[data.day >= t]


def metrics(labels, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel().tolist()
    both = len(set(labels)) == 2
    return {"n": len(labels), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "cost": fp + 5 * fn, "roc_auc": float(roc_auc_score(labels, scores)) if both else None,
            "average_precision": float(average_precision_score(labels, scores)) if both else None,
            "brier": float(np.mean((np.asarray(labels) - scores) ** 2))}


def psi(reference, observed):
    # Reference deciles with open-ended outer bins and additive half-count smoothing.
    cuts = np.unique(np.quantile(reference, np.arange(.1, 1, .1)))
    bins = np.r_[-np.inf, cuts, np.inf]
    distributions = []
    for values in (reference, observed):
        counts = np.histogram(values, bins)[0] + .5
        distributions.append(counts / counts.sum())
    p, q = distributions
    return float(np.sum((q - p) * np.log(q / p)))


def evaluate(data):
    train, valid, test = prepare(data)
    if train.label.nunique() < 2:
        raise ValueError("Training requires both classes")
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=41, max_iter=500))
    model.fit(train[FEATURES], train.label)
    validation_scores = model.predict_proba(valid[FEATURES])[:, 1]
    candidates = np.arange(1, 100) / 100
    threshold = float(min(candidates, key=lambda x: metrics(valid.label, validation_scores, x)["cost"]))
    scores = model.predict_proba(test[FEATURES])[:, 1]
    drift = {feature: psi(train[feature], test[feature]) for feature in FEATURES}
    report = {"model": VERSION, "threshold": threshold,
              "windows": [{"n": len(part), "first": str(part.day.min().date()),
                           "last": str(part.day.max().date())} for part in (train, valid, test)],
              "validation": metrics(valid.label, validation_scores, threshold),
              "test": metrics(test.label, scores, threshold), "psi": drift,
              "alerts": sorted(k for k, v in drift.items() if v >= .2), "segments": {}}
    traces = test[["id", "day", "segment", "label"]].copy()
    traces["score"] = scores
    traces["decision"] = (scores >= threshold).astype(int)
    for segment, group in traces.groupby("segment"):
        report["segments"][str(segment)] = metrics(group.label, group.score.to_numpy(), threshold)
    return report, traces


def record(db, report, traces):
    payload = json.dumps(report, sort_keys=True, allow_nan=False)
    rows = traces.to_json(orient="records", date_format="iso", double_precision=15)
    run = hashlib.sha256((payload + rows).encode()).hexdigest()
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS run (id TEXT PRIMARY KEY, report TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS prediction (
            run TEXT, event TEXT, day TEXT, segment TEXT, label INTEGER, score REAL, decision INTEGER,
            PRIMARY KEY (run, event))""")
        db.execute("INSERT OR IGNORE INTO run VALUES (?, ?)", (run, payload))
        db.executemany("INSERT OR IGNORE INTO prediction VALUES (?,?,?,?,?,?,?)",
                       [(run, str(r.id), r.day.isoformat(), str(r.segment), int(r.label),
                         float(r.score), int(r.decision)) for r in traces.itertuples()])
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="Defaults to deterministic synthetic decisions")
    parser.add_argument("--db", default="runs.sqlite")
    args = parser.parse_args()
    dataset = pd.read_csv(args.csv, dtype={"id": str, "segment": str}) if args.csv else synthetic()
    report, predictions = evaluate(dataset)
    with closing(sqlite3.connect(args.db)) as database:
        print(json.dumps({"run": record(database, report, predictions), **report}, indent=2))
