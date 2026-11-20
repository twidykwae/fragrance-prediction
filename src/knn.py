"""k-Nearest Neighbors. Run from the project root: python -m src.knn

We tune on the validation set only. The test set is not used here.
We run both targets: "six" families and the "four" Michael Edwards families.

kNN has two steps:
1. Find the k train perfumes that are nearest to a val perfume.
2. Let them vote. The family with the most votes wins.

Distance choices (features are 0/1 note columns):
- euclidean: the default. It also counts the notes that only one perfume has,
  so perfumes with many notes look far from everything.
- cosine: it compares the share of notes in common. Note count matters less.
- jaccard: notes in common / notes in total. Made for 0/1 data.

We do not use StandardScaler. Every feature is already 0 or 1. Scaling would make
rare notes count much more than common notes. Cosine and Jaccard already adjust
for the number of notes in each perfume, and they learn nothing from train.

Speed: Jaccard is slow in scikit-learn. So we find the neighbors one time per
(min_count, metric), with the largest k. Then we count the votes for each k.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier

from src.family_map import FAMILIES, FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import build_features

STAGES = ["top", "mid", "base"]
MIN_COUNTS = [1, 5, 10, 20]
METRICS = ["euclidean", "cosine", "jaccard"]
# Odd k values give fewer ties in the vote
K_VALUES = [1, 3, 5, 11, 21, 41, 81]
# "distance": near neighbors get a bigger vote than far neighbors
WEIGHTS = ["uniform", "distance"]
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
    # 3a. The note columns come from train only (no leakage)
    X_train, X_val, column_names = build_features(train, val, STAGES, min_count)
    for metric in METRICS:
        # 3b. Jaccard in scikit-learn needs a normal (dense) table of True/False
        X_fit = X_train
        X_ask = X_val
        if metric == "jaccard":
            X_fit = X_train.toarray().astype(bool)
            X_ask = X_val.toarray().astype(bool)

        # 3c. Find the nearest train perfumes for each val perfume, one time only.
        # The labels do not matter for this step.
        finder = KNeighborsClassifier(metric=metric, algorithm="brute", n_jobs=-1)
        finder.fit(X_fit, train["family"])
        distances, neighbors = finder.kneighbors(X_ask, n_neighbors=max(K_VALUES))

        for family_set in FAMILY_SETS:
            target = "family_" + family_set
            labels = FAMILY_SETS[family_set]
            # neighbor_families[i, j] = family of the j-th nearest neighbor of val perfume i
            # to_numpy(dtype=str) gives a plain array, so a 2D index works
            train_families = train[target].to_numpy(dtype=str)
            neighbor_families = train_families[neighbors]
            for k in K_VALUES:
                for weights in WEIGHTS:
                    # 3d. Vote weights: 1 for "uniform", 1 / distance for "distance".
                    # The tiny number stops a division by zero.
                    if weights == "uniform":
                        vote = np.ones((len(val), k))
                    else:
                        vote = 1 / (distances[:, :k] + 1e-9)

                    # 3e. Add up the votes for each family. The biggest total wins.
                    totals = np.zeros((len(val), len(labels)))
                    for column, family in enumerate(labels):
                        is_family = neighbor_families[:, :k] == family
                        totals[:, column] = (vote * is_family).sum(axis=1)
                    pred = np.array(labels)[totals.argmax(axis=1)]

                    # 3f. Macro-F1 gives each family the same weight, so small families count
                    f1_all = f1_score(val[target], pred, average="macro")
                    f1_clean = f1_score(val[target][val_clean], pred[val_clean], average="macro")
                    results.append({
                        "family_set": family_set,
                        "min_count": min_count,
                        "metric": metric,
                        "k": k,
                        "weights": weights,
                        "n_features": len(column_names),
                        "val_macro_f1": round(f1_all, 4),
                        "val_macro_f1_no_conflict": round(f1_clean, 4),
                        "val_accuracy": round((pred == val[target]).mean(), 4),
                    })
        print("done: min_count", min_count, "metric", metric, flush=True)

# 4. Sort the settings by macro-F1 on all val rows
results = pd.DataFrame(results)
results = results.sort_values("val_macro_f1", ascending=False)

# 5. For each family set, fit the best setting with scikit-learn and show per-class results
summary = {}
for family_set in FAMILY_SETS:
    target = "family_" + family_set
    labels = FAMILY_SETS[family_set]
    part = results[results["family_set"] == family_set]
    best = part.iloc[0]
    print("\n=== " + family_set + " families ===")
    print(part.head(5).to_string(index=False))
    print("Best macro-F1 for each metric:")
    print(part.groupby("metric")["val_macro_f1"].max())

    # 5a. Fit the best setting again, this time with the normal scikit-learn model
    X_train, X_val, column_names = build_features(train, val, STAGES, int(best["min_count"]))
    if best["metric"] == "jaccard":
        X_train = X_train.toarray().astype(bool)
        X_val = X_val.toarray().astype(bool)
    model = KNeighborsClassifier(n_neighbors=int(best["k"]), weights=best["weights"],
                                 metric=best["metric"], algorithm="brute", n_jobs=-1)
    model.fit(X_train, train[target])
    pred = model.predict(X_val)

    # 5b. Check: our own vote count must give the same score as scikit-learn
    f1_sklearn = round(f1_score(val[target], pred, average="macro"), 4)
    print("macro-F1 from our vote:", best["val_macro_f1"], "| from scikit-learn:", f1_sklearn)

    # 5c. Per-class results, so that small families are visible
    print(classification_report(val[target], pred, labels=labels, digits=3))
    matrix = confusion_matrix(val[target], pred, labels=labels)
    print("Confusion matrix (rows = true family, columns = predicted family):")
    print(pd.DataFrame(matrix, index=labels, columns=labels))
    summary[family_set] = {
        "best_setting": best.to_dict(),
        "sklearn_check_macro_f1": f1_sklearn,
        "per_class": classification_report(val[target], pred, labels=labels, output_dict=True),
        "confusion_matrix": matrix.tolist(),
        "labels": labels,
    }

# 6. Save all results, so that the report can use them
os.makedirs("reports", exist_ok=True)
results.to_csv("reports/knn_val_results.csv", index=False)
with open("reports/knn_val.json", "w", encoding="utf-8") as out_file:
    json.dump(summary, out_file, indent=2, default=str)
