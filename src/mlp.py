"""MLP (a small neural network). Run from the project root: python -m src.mlp

How we choose the setting (the same as src/logreg.py):
1. 5-fold cross-validation inside TRAIN. We keep the mean and the spread (std).
2. The setting with the best mean macro-F1 wins.
3. We train the winner on all of train and score it one time on VAL.
The test set is not used here.
We run both targets: "six" families and the "four" Michael Edwards families.

Choices:
- hidden_layer_sizes sets the size of the network. (64,) = one layer of 64 units.
  (128, 64) = two layers. A bigger network can learn more, but it can also overfit.
- alpha is the regularization. A bigger alpha keeps the weights small (simpler model).
- early_stopping: the MLP keeps 10% of its training rows aside. It stops when the
  score on that part stops getting better. The held-out fold and val are not used for this.
- We do not scale the features. Every feature is already 0 or 1.
- No class weights. This is the same as kNN, so the imbalance effect stays visible.
- Training starts from random weights. random_state = SEED makes each run the same.
"""

import json
import os

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier

from src.family_map import FAMILIES, FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import build_features, make_folds

SEED = 42
STAGES = ["top", "mid", "base"]
MIN_COUNTS = [1, 5, 20]
HIDDEN_SIZES = [(64,), (128,), (128, 64)]
ALPHAS = [0.0001, 0.001, 0.01, 0.1]
FAMILY_SETS = {"six": FAMILIES, "four": FOUR_FAMILIES}
SETTING = ["family_set", "min_count", "hidden", "alpha"]

# 1. Load the data. keep_default_na=False keeps an empty note stage as "".
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
val = pd.read_csv("data/processed/val.csv", keep_default_na=False)
val_clean = (val["label_conflict"] == 0).values

# 2. Make one target column for each family set
train["family_six"] = train["family"]
val["family_six"] = val["family"]
train["family_four"] = train["family"].map(SIX_TO_FOUR)
val["family_four"] = val["family"].map(SIX_TO_FOUR)

# 3. Make the 5 folds inside train (the same folds for every model)
folds = make_folds(train, SEED)

# 4. Cross-validation: score every setting on every fold
fold_scores = []
for min_count in MIN_COUNTS:
    for fold_number, (fit_rows, held_rows) in enumerate(folds):
        fit_part = train.iloc[fit_rows]
        held_part = train.iloc[held_rows]
        # 4a. The note columns come from the 4 fit folds only (no leakage)
        X_fit, X_held, column_names = build_features(fit_part, held_part, STAGES, min_count)
        for family_set in FAMILY_SETS:
            target = "family_" + family_set
            for hidden in HIDDEN_SIZES:
                for alpha in ALPHAS:
                    model = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, early_stopping=True,
                                          max_iter=200, random_state=SEED)
                    model.fit(X_fit, fit_part[target])
                    pred = model.predict(X_held)
                    fold_scores.append({
                        "family_set": family_set,
                        "min_count": min_count,
                        "hidden": str(hidden),
                        "alpha": alpha,
                        "fold": fold_number,
                        "epochs": model.n_iter_,
                        "macro_f1": f1_score(held_part[target], pred, average="macro"),
                    })
        print("done: min_count", min_count, "fold", fold_number, flush=True)

# 5. Mean and spread over the 5 folds for each setting
fold_scores = pd.DataFrame(fold_scores)
cv = fold_scores.groupby(SETTING)["macro_f1"].agg(["mean", "std"]).reset_index()
cv = cv.rename(columns={"mean": "cv_macro_f1_mean", "std": "cv_macro_f1_std"})
epochs = fold_scores.groupby(SETTING)["epochs"].mean().reset_index()
cv = cv.merge(epochs, on=SETTING)
cv = cv.sort_values("cv_macro_f1_mean", ascending=False)

# 6. For each family set: train the best setting on all of train, score it on val
summary = {}
for family_set in FAMILY_SETS:
    target = "family_" + family_set
    labels = FAMILY_SETS[family_set]
    part = cv[cv["family_set"] == family_set]
    best = part.iloc[0]
    print("\n=== " + family_set + " families ===")
    print(part.head(5).round(4).to_string(index=False))
    print("Best mean CV macro-F1 for each network size:")
    print(part.groupby("hidden")["cv_macro_f1_mean"].max().round(4))

    # 6a. Fit the winner on all of train. The same seed gives the same start.
    # The text "(128, 64)" is turned back into the numbers 128 and 64.
    hidden = []
    for size in best["hidden"].strip("(),").split(","):
        hidden.append(int(size))
    X_train, X_val, column_names = build_features(train, val, STAGES, int(best["min_count"]))
    model = MLPClassifier(hidden_layer_sizes=tuple(hidden), alpha=best["alpha"], early_stopping=True,
                          max_iter=200, random_state=SEED)
    model.fit(X_train, train[target])
    pred = model.predict(X_val)

    # 6b. Val scores: on all rows, and on rows with no label conflict
    val_scores = {
        "val_macro_f1": round(f1_score(val[target], pred, average="macro"), 4),
        "val_macro_f1_no_conflict": round(f1_score(val[target][val_clean], pred[val_clean], average="macro"), 4),
        "val_accuracy": round(float((pred == val[target]).mean()), 4),
    }
    print("Val:", val_scores)

    # 6c. Per-class results, so that small families are visible
    print(classification_report(val[target], pred, labels=labels, digits=3))
    matrix = confusion_matrix(val[target], pred, labels=labels)
    print("Confusion matrix (rows = true family, columns = predicted family):")
    print(pd.DataFrame(matrix, index=labels, columns=labels))
    summary[family_set] = {
        "best_setting": best.to_dict(),
        "val": val_scores,
        "per_class": classification_report(val[target], pred, labels=labels, output_dict=True),
        "confusion_matrix": matrix.tolist(),
        "labels": labels,
    }

# 7. Save all results, so that the report can use them
os.makedirs("reports", exist_ok=True)
cv.to_csv("reports/mlp_cv_results.csv", index=False)
with open("reports/mlp_val.json", "w", encoding="utf-8") as out_file:
    json.dump(summary, out_file, indent=2, default=str)
