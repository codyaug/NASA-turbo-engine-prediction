# Turbofan Engine Predictive Maintenance

A machine learning study of turbofan engine sensor data, exploring early warning of impending failure using the NASA C-MAPSS FD001 benchmark.

## Problem

Given operational settings and sensor measurements for an engine cycle, classify whether the engine is within its final 30 cycles. This is an experimental predictive maintenance baseline.

## Approach

- Load cycle-level operating settings and 21 sensor measurements.
- Derive the binary target from each engine's remaining observed cycles.
- Compare logistic regression, decision tree, random forest, and a Keras neural network.
- Evaluate accuracy and precision and visualize model comparisons.

## Run the notebook

1. Use a Python environment with Jupyter, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, and a TensorFlow-backed Keras installation.
2. Obtain the NASA C-MAPSS FD001 training dataset from its authorized distribution and place `train_FD001.txt` at `data/train_FD001.txt` relative to the repository root.
3. Open [NASA turbo engine prediction.ipynb](NASA%20turbo%20engine%20prediction.ipynb) from the repository root and execute the cells in order.

The notebook uses a relative dataset path and contains no saved execution outputs. Dependency versions and end-to-end execution have yet to be revalidated.

## Evaluation and limitations

The original notebook uses a seeded random split of individual observations and scales features using training-set statistics. Because observations from the same engine can appear in both partitions, its metrics should be interpreted as exploratory results. A more rigorous evaluation should hold out entire engine units, report precision, recall, F1 and precision-recall AUC, and reserve an independent test set for final evaluation.

No production readiness or independently reproduced performance is claimed.

## Reproducible offline baseline

For a lightweight logistic-regression evaluation without TensorFlow or Jupyter, use Python 3.11 or newer:

```bash
python -m pip install -r requirements-baseline.txt
python evaluate_baseline.py data/train_FD001.txt
```

This entry point splits by engine unit before fitting the scaler and classifier, and reports accuracy, precision, recall, F1 and average precision. The split and data-loading pipeline passed a synthetic-data smoke test (eight training engines and two held-out engines). This verifies execution and split behavior, not real FD001 performance; benchmark validation remains pending.

## Offline inference

After installing the baseline dependencies, obtain a separate FD001 observation file and run:

```bash
python predict_baseline.py data/train_FD001.txt data/test_FD001.txt > predictions.csv
```

The command fits a fresh logistic regression pipeline on complete run-to-failure training trajectories and emits `unit`, `cycle`, and `near_failure_score` columns. Scores are experimental classification probabilities, not remaining useful life estimates or certified maintenance decisions. Use genuinely independent observations; different filenames alone do not establish independence. Six offline runtime checks passed using synthetic data, including deterministic output, schema and probability bounds, and rejection of invalid inputs. These checks do not establish benchmark accuracy or validate the pinned dependency environment.

Run the committed regression suite from the repository root:

```bash
python -m unittest test_predict_baseline
```

The committed suite uses synthetic data and requires no external dataset. Its execution is pending independent verification.

## Engineering roadmap

- Validate the engine-level baseline on the actual FD001 benchmark and independently reproduce metrics.
- Execute the committed inference regression suite in the pinned environment.
- Add model artifact versioning, input validation, and automated tests.
- Benchmark an inference API before considering deployment.
