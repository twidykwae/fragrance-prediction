"""Show the size of the note features for each cutoff. Run: python -m src.features

This script saves nothing. The model scripts call build_features (src/utils.py)
themselves, because the best cutoff is chosen later on the validation set.
"""

import pandas as pd

from src.utils import build_features

STAGES = ["top", "mid", "base"]
CUTOFFS = [1, 5, 10, 20]

# keep_default_na=False keeps an empty note stage as "" and not as NaN
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
val = pd.read_csv("data/processed/val.csv", keep_default_na=False)

for min_count in CUTOFFS:
    # 1. Build the columns from train only, then apply them to val
    X_train, X_val, column_names = build_features(train, val, STAGES, min_count)

    # 2. Count perfumes with no 1s at all. The model can only guess for them.
    train_empty = (X_train.sum(axis=1) == 0).sum()
    val_empty = (X_val.sum(axis=1) == 0).sum()

    # 3. Print one line per cutoff
    print("cutoff", min_count, "| columns", len(column_names),
          "| train perfumes with no notes", train_empty,
          "| val perfumes with no notes", val_empty)
