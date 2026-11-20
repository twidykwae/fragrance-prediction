#!/usr/bin/env bash
# Run the full pipeline. Run from the project root: bash scripts/run_all.sh
# Run scripts/get_data.sh first.
set -euo pipefail

# 1. Raw data -> data/processed/perfumes_clean.csv
python -m src.clean

# 2. Clean data -> train.csv, val.csv, test.csv
python -m src.split

# 3. Logistic Regression, tuned on val -> reports/logreg_val_results.csv + logreg_val.json
python -m src.logreg

# 4. kNN, tuned on val -> reports/knn_val_results.csv + knn_val.json
python -m src.knn
