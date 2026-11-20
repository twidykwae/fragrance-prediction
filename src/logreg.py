"""Logistic Regression baseline. Run from the project root: python -m src.logreg

We tune on the validation set only. The test set is not used here.

We run two targets:
- "six": the six main families (src/family_map.py)
- "four": the four Michael Edwards families (extra analysis)

Rule D decision: we train on ALL rows, also the rows with label_conflict = 1.
A test run without these rows changed val macro-F1 by only 0.001 (0.4125 -> 0.4134).
So removing them gives no benefit, and we keep more data.
We still score val two times: on all val rows, and on val rows with no conflict.
"""

import json
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.family_map import FAMILIES, FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import build_features

SEED = 42
STAGES = ["top", "mid", "base"]
MIN_COUNTS = [1, 5, 10, 20]
# C is the opposite of regularization strength. Small C = simpler model.
C_VALUES = [0.01, 0.1, 1, 10]
# "balanced" gives small families more weight, so the model does not ignore them
CLASS_WEIGHTS = [None, "balanced"]
FAMILY_SETS = {"six": FAMILIES, "four": FOUR_FAMILIES}

# 1. Load the data. keep_default_na=False keeps an empty note stage as "".
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
val = pd.read_csv("data/processed/val.csv", keep_default_na=False)
val_clean = (val["label_conflict"] == 0).values

# 2. Make one target column for each family set
train["family_six"] = train["family"]
val["family_six"] = val["family"]
train["family_four"] = train["family"].map(SIX_TO_FOUR)
val["family_four"] = val["family"].map(SIX_TO_FOUR)

# 3. Try every setting and score it on val
results = []
for min_count in MIN_COUNTS:
    # 3a. The note columns come from train only (no leakage).
    # We do not scale them, because every feature is already 0 or 1.
    X_train, X_val, column_names = build_features(train, val, STAGES, min_count)
    for family_set in FAMILY_SETS:
        target = "family_" + family_set
        for C in C_VALUES:
            for class_weight in CLASS_WEIGHTS:
                # 3b. Fit on train and predict val
                model = LogisticRegression(C=C, class_weight=class_weight, max_iter=3000, random_state=SEED)
                model.fit(X_train, train[target])
                pred = model.predict(X_val)

                # 3c. Macro-F1 gives each family the same weight, so small families count
                f1_all = f1_score(val[target], pred, average="macro")
                f1_clean = f1_score(val[target][val_clean], pred[val_clean], average="macro")
                accuracy = (pred == val[target]).mean()
                results.append({
                    "family_set": family_set,
                    "min_count": min_count,
                    "C": C,
                    "class_weight": str(class_weight),
                    "n_features": len(column_names),
                    "val_macro_f1": round(f1_all, 4),
                    "val_macro_f1_no_conflict": round(f1_clean, 4),
                    "val_accuracy": round(accuracy, 4),
                })
                print(results[-1])

# 4. Sort the settings by macro-F1 on all val rows
results = pd.DataFrame(results)
results = results.sort_values("val_macro_f1", ascending=False)

# 5. For each family set, fit the best setting again and show per-class results on val
summary = {}
for family_set in FAMILY_SETS:
    target = "family_" + family_set
    labels = FAMILY_SETS[family_set]
    best = results[results["family_set"] == family_set].iloc[0]
    print("\n=== " + family_set + " families ===")
    print(results[results["family_set"] == family_set].head(5).to_string(index=False))

    # 5a. Fit the best setting again
    class_weight = None
    if best["class_weight"] == "balanced":
        class_weight = "balanced"
    X_train, X_val, column_names = build_features(train, val, STAGES, int(best["min_count"]))
    model = LogisticRegression(C=best["C"], class_weight=class_weight, max_iter=3000, random_state=SEED)
    model.fit(X_train, train[target])
    pred = model.predict(X_val)

    # 5b. Per-class results, so that small families are visible
    print(classification_report(val[target], pred, labels=labels, digits=3))
    matrix = confusion_matrix(val[target], pred, labels=labels)
    print("Confusion matrix (rows = true family, columns = predicted family):")
    print(pd.DataFrame(matrix, index=labels, columns=labels))
    summary[family_set] = {
        "best_setting": best.to_dict(),
        "per_class": classification_report(val[target], pred, labels=labels, output_dict=True),
        "confusion_matrix": matrix.tolist(),
        "labels": labels,
    }

# 6. Save all results, so that the report can use them
os.makedirs("reports", exist_ok=True)
results.to_csv("reports/logreg_val_results.csv", index=False)
with open("reports/logreg_val.json", "w", encoding="utf-8") as out_file:
    json.dump(summary, out_file, indent=2, default=str)
