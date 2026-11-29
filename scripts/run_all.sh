#!/usr/bin/env bash
# Run the full pipeline. Run from the project root: bash scripts/run_all.sh
# Run scripts/get_data.sh first.
set -euo pipefail

# 1. Raw data -> data/processed/perfumes_clean.csv
python -m src.clean

# 2. Clean data -> train.csv, val.csv, test.csv
python -m src.split

# 3-5. The three models. Each one is tuned with 5-fold CV inside train, then scored on val.
# Output: reports/<model>_cv_results.csv + reports/<model>_val.json
python -m src.logreg
python -m src.knn
python -m src.mlp

# 6. Top-k check on val: are the mistakes near-misses (the second family)?
python -m src.topk

# 7. Diagnosis: why is macro-F1 low? (label consistency, blends, learned notes)
python -m src.diagnose

# 8. Bias-variance: validation curves and learning curves -> reports/figures/
python -m src.bias_variance

# 9. Training curves: train vs validation per epoch (MLP) and per train size (LogReg, kNN)
python -m src.training_curves

# 10. Experiment 2: which note stage (top / mid / base) predicts the family best
python -m src.stages
