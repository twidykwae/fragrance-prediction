"""k-Nearest Neighbors. Run from the project root: python -m src.knn

How we choose the setting (the same as src/logreg.py):
1. 5-fold cross-validation inside TRAIN. We keep the mean and the spread (std).
2. The setting with the best mean macro-F1 wins.
3. We train the winner on all of train and score it one time on VAL.
The test set is not used here.
We run both targets: "six" families and the "four" Michael Edwards families.

kNN has two steps:
1. Find the k train perfumes that are nearest to a perfume.
2. Let them vote. The family with the most votes wins.

Distance choices (features are 0/1 note columns):
- euclidean: the default. It also counts the notes that only one perfume has,
  so perfumes with many notes look far from everything.
- cosine: it compares the share of notes in common. Note count matters less.
- jaccard: notes in common / notes in total. Made for 0/1 data.

We do not use StandardScaler. Every feature is already 0 or 1. Scaling would make
rare notes count much more than common notes. Cosine and Jaccard already adjust
for the number of notes in each perfume, and they learn nothing from train.

No class-balanced vote (decision): the weak recall of small families is a finding.

Speed: Jaccard is slow in scikit-learn. So we find the neighbors one time per
(min_count, fold, metric), with the largest k. Then we count the votes for each k.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier

from src.family_map import FAMILIES, FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import build_features, make_folds

SEED = 42
STAGES = ["top", "mid", "base"]
MIN_COUNTS = [1, 5, 10, 20]
METRICS = ["euclidean", "cosine", "jaccard"]
# Odd k values give fewer ties in the vote
K_VALUES = [1, 3, 5, 11, 21, 41, 81]
# "distance": near neighbors get a bigger vote than far neighbors
WEIGHTS = ["uniform", "distance"]
FAMILY_SETS = {"six": FAMILIES, "four": FOUR_FAMILIES}
SETTING = ["family_set", "min_count", "metric", "k", "weights"]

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
        for metric in METRICS:
            # 4b. Jaccard in scikit-learn needs a normal (dense) table of True/False
            X_search = X_fit
            X_ask = X_held
            if metric == "jaccard":
                X_search = X_fit.toarray().astype(bool)
                X_ask = X_held.toarray().astype(bool)

            # 4c. Find the nearest perfumes one time only. The labels do not matter here.
            finder = KNeighborsClassifier(metric=metric, algorithm="brute", n_jobs=-1)
            finder.fit(X_search, fit_part["family"])
            distances, neighbors = finder.kneighbors(X_ask, n_neighbors=max(K_VALUES))

            for family_set in FAMILY_SETS:
                target = "family_" + family_set
                labels = FAMILY_SETS[family_set]
                # neighbor_families[i, j] = family of the j-th nearest neighbor of perfume i.
                # to_numpy(dtype=str) gives a plain array, so a 2D index works.
                fit_families = fit_part[target].to_numpy(dtype=str)
                neighbor_families = fit_families[neighbors]
                for k in K_VALUES:
                    for weights in WEIGHTS:
                        # 4d. Vote weights: 1 for "uniform", 1 / distance for "distance".
                        # The tiny number stops a division by zero.
                        if weights == "uniform":
                            vote = np.ones((len(held_part), k))
                        else:
                            vote = 1 / (distances[:, :k] + 1e-9)

                        # 4e. Add up the votes for each family. The biggest total wins.
                        totals = np.zeros((len(held_part), len(labels)))
                        for column, family in enumerate(labels):
                            is_family = neighbor_families[:, :k] == family
                            totals[:, column] = (vote * is_family).sum(axis=1)
                        pred = np.array(labels)[totals.argmax(axis=1)]
                        fold_scores.append({
                            "family_set": family_set,
                            "min_count": min_count,
                            "metric": metric,
                            "k": k,
                            "weights": weights,
                            "fold": fold_number,
                            "macro_f1": f1_score(held_part[target], pred, average="macro"),
                        })
        print("done: min_count", min_count, "fold", fold_number, flush=True)

# 5. Mean and spread over the 5 folds for each setting
fold_scores = pd.DataFrame(fold_scores)
cv = fold_scores.groupby(SETTING)["macro_f1"].agg(["mean", "std"]).reset_index()
cv = cv.rename(columns={"mean": "cv_macro_f1_mean", "std": "cv_macro_f1_std"})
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
    print("Best mean CV macro-F1 for each metric:")
    print(part.groupby("metric")["cv_macro_f1_mean"].max().round(4))

    # 6a. Fit the winner on all of train, with the normal scikit-learn model
    X_train, X_val, column_names = build_features(train, val, STAGES, int(best["min_count"]))
    if best["metric"] == "jaccard":
        X_train = X_train.toarray().astype(bool)
        X_val = X_val.toarray().astype(bool)
    model = KNeighborsClassifier(n_neighbors=int(best["k"]), weights=best["weights"],
                                 metric=best["metric"], algorithm="brute", n_jobs=-1)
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
cv.to_csv("reports/knn_cv_results.csv", index=False)
with open("reports/knn_val.json", "w", encoding="utf-8") as out_file:
    json.dump(summary, out_file, indent=2, default=str)
