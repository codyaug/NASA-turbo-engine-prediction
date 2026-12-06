"""Offline demonstration: train on complete FD001 trajectories and score separate observations.

Usage: python predict_baseline.py data/train_FD001.txt data/test_FD001.txt
Scores are experimental proximity-to-failure estimates, not remaining useful life
or certified maintenance decisions. No network access or model deserialization.
"""
import argparse
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from evaluate_baseline import FEATURES, load_data


def predict(training, observations):
    target = (training.groupby("unit")["cycle"].transform("max") - training["cycle"] <= 30).astype(int)
    if target.nunique() != 2:
        raise ValueError("Training requires both target classes")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(training[FEATURES], target)
    result = observations[["unit", "cycle"]].copy()
    result["near_failure_score"] = model.predict_proba(observations[FEATURES])[:, 1]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", help="Complete run-to-failure training trajectories")
    parser.add_argument("observations", help="Separate 26-column FD001 observations")
    args = parser.parse_args()
    from pathlib import Path
    if Path(args.training).resolve() == Path(args.observations).resolve():
        parser.error("Use separate training and observation files")
    print(predict(load_data(args.training), load_data(args.observations)).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
