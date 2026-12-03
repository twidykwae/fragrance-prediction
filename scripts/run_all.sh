#!/usr/bin/env bash
# Run the full pipeline. Run from the project root: bash scripts/run_all.sh
# Run scripts/get_data.sh first.
set -euo pipefail

# 1. Raw data -> data/processed/perfumes_clean.csv
python -m src.clean

# 2. Clean data -> train.csv, val.csv, test.csv
python -m src.split

# 3. Experiment 1 + 3: tune the three models with 5-fold CV inside train, score on val.
# Output: reports/<model>_cv_four.csv + reports/<model>_val_four.json
python -m src.logreg
python -m src.knn
python -m src.mlp

# 4. Experiment 2: which note stage (top / mid / base) predicts the family best
python -m src.stages

# 5. Experiment 4: learning curves (does more data help?)
python -m src.learning_curves

# 6. Extra: multi-label target (a blend can have two families)
python -m src.multilabel

# Class imbalance: recall per family for each model (reads the val results, trains nothing)
python -m src.imbalance

# Final test: score each model ONE time on the test set (run last)
python -m src.final_test
