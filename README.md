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

## Engineering roadmap

- Introduce an engine-level evaluation split and a reproducible dependency specification.
- Extract training and inference into testable Python modules.
- Add model artifact versioning, input validation, and automated tests.
- Benchmark an inference API before considering deployment.
