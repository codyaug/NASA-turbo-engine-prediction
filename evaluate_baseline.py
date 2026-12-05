"""Offline, engine-disjoint C-MAPSS FD001 evaluation baseline."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *FEATURES]


def load_data(path):
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(COLUMNS) or frame.empty:
        raise ValueError("Expected nonempty FD001 data with 26 columns")
    frame.columns = COLUMNS
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite measurements")
    return frame


def evaluate(frame):
    target = (frame.groupby("unit")["cycle"].transform("max") - frame["cycle"] <= 30).astype(int)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(frame, target, frame["unit"]))
    train_units = set(frame.iloc[train]["unit"])
    test_units = set(frame.iloc[test]["unit"])
    if train_units & test_units:
        raise RuntimeError("Engine overlap")
    if target.iloc[train].nunique() != 2 or target.iloc[test].nunique() != 2:
        raise ValueError("Both classes are required in each partition")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(frame.iloc[train][FEATURES], target.iloc[train])
    predicted = model.predict(frame.iloc[test][FEATURES])
    scores = model.predict_proba(frame.iloc[test][FEATURES])[:, 1]
    actual = target.iloc[test]
    return {"train_engines": len(train_units), "test_engines": len(test_units),
            "accuracy": accuracy_score(actual, predicted), "precision": precision_score(actual, predicted, zero_division=0),
            "recall": recall_score(actual, predicted, zero_division=0), "f1": f1_score(actual, predicted, zero_division=0),
            "average_precision": average_precision_score(actual, scores)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="data/train_FD001.txt")
    args = parser.parse_args()
    print(json.dumps(evaluate(load_data(args.path)), indent=2))
