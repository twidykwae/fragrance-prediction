"""Experiment 2: which note stage predicts the family best? Run from the project root:
python -m src.stages

We use 7 stage subsets: top, mid, base, each pair, and all three.
Each model keeps its best setting from tuning (src/logreg.py, src/knn.py, src/mlp.py).
We do not tune again for each subset. That would cost 7 times the cluster time.
Tuning already showed that the settings change CV macro-F1 by less than the fold spread.

For each subset and model:
1. Grouped 5-fold CV inside TRAIN (the same folds as tuning). We keep the mean and the std.
2. Train on all of train and score one time on VAL. Per-family F1 shows which stage helps which family.
The test set is not used here.

A stage can win only because it has more notes. So we also save the number of note
columns and the mean number of notes per perfume for each subset.
"""

import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier

from src.family_map import FAMILIES, FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import build_features, make_folds

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Early stopping can end the MLP before it converges. That is expected.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
SUBSETS = {
    "top": ["top"],
    "mid": ["mid"],
    "base": ["base"],
    "top+mid": ["top", "mid"],
    "top+base": ["top", "base"],
    "mid+base": ["mid", "base"],
    "all": ["top", "mid", "base"],
}
FAMILY_SETS = {"six": FAMILIES, "four": FOUR_FAMILIES}
MODELS = ["logreg", "knn", "mlp"]

# 1. The best setting of each model, from the tuning runs (see CLAUDE.md, "Model results")
BEST = {
    ("logreg", "six"): {"min_count": 1, "C": 0.1},
    ("logreg", "four"): {"min_count": 1, "C": 0.1},
    ("knn", "six"): {"min_count": 20, "k": 21},
    ("knn", "four"): {"min_count": 10, "k": 21},
    ("mlp", "six"): {"min_count": 1, "hidden": (128,), "alpha": 0.1},
    ("mlp", "four"): {"min_count": 5, "hidden": (64,), "alpha": 0.01},
}

# 2. Load the data and make one target column for each family set
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
val = pd.read_csv("data/processed/val.csv", keep_default_na=False)
train["family_six"] = train["family"]
val["family_six"] = val["family"]
train["family_four"] = train["family"].map(SIX_TO_FOUR)
val["family_four"] = val["family"].map(SIX_TO_FOUR)

# 3. The same 5 folds as the tuning scripts
folds = make_folds(train, SEED)

# 4. Splits to score: the 5 CV folds, then "val" (fit on all of train, score on val)
SPLITS = []
for fold_number, (fit_rows, held_rows) in enumerate(folds):
    SPLITS.append((str(fold_number), train.iloc[fit_rows], train.iloc[held_rows]))
SPLITS.append(("val", train, val))

records = []
for split_name, fit_part, held_part in SPLITS:
    for subset_name, stages in SUBSETS.items():
        # The kNN neighbors depend only on the features, so we find them once per min_count
        neighbor_cache = {}
        for family_set, labels in FAMILY_SETS.items():
            target = "family_" + family_set
            fit_true = fit_part[target].to_numpy(dtype=str)
            held_true = held_part[target].to_numpy(dtype=str)
            for model_name in MODELS:
                best = BEST[(model_name, family_set)]
                min_count = best["min_count"]
                # 5. Note columns from the fit part only (no leakage). No scaling: features are 0/1.
                X_fit, X_held, column_names = build_features(fit_part, held_part, stages, min_count)

                # 6. Train the model with its best setting and predict the held part
                if model_name == "logreg":
                    model = LogisticRegression(C=best["C"], class_weight="balanced", max_iter=3000,
                                               random_state=SEED)
                    model.fit(X_fit, fit_true)
                    pred = model.predict(X_held)
                elif model_name == "mlp":
                    model = MLPClassifier(hidden_layer_sizes=best["hidden"], alpha=best["alpha"],
                                          early_stopping=True, max_iter=200, random_state=SEED)
                    model.fit(X_fit, fit_true)
                    pred = model.predict(X_held)
                else:
                    # 6a. kNN: Jaccard distance, k 21, distance-weighted vote (the same as src/knn.py)
                    if min_count not in neighbor_cache:
                        finder = NearestNeighbors(n_neighbors=best["k"], metric="jaccard", algorithm="brute",
                                                  n_jobs=-1)
                        finder.fit(X_fit.toarray().astype(bool))
                        neighbor_cache[min_count] = finder.kneighbors(X_held.toarray().astype(bool))
                    distances, neighbors = neighbor_cache[min_count]
                    # A perfume with no notes in these stages gets nan distances. Treat them as far away.
                    distances = np.nan_to_num(distances, nan=1.0)
                    vote = 1 / (distances + 1e-9)
                    neighbor_families = fit_true[neighbors]
                    totals = np.zeros((len(held_part), len(labels)))
                    for column, family in enumerate(labels):
                        totals[:, column] = (vote * (neighbor_families == family)).sum(axis=1)
                    pred = np.array(labels)[totals.argmax(axis=1)]

                # 7. Keep the scores, the per-family F1, and how many notes the subset has
                notes_per_perfume = np.asarray(X_held.sum(axis=1)).ravel()
                record = {
                    "split": split_name,
                    "subset": subset_name,
                    "family_set": family_set,
                    "model": model_name,
                    "macro_f1": f1_score(held_true, pred, average="macro"),
                    "accuracy": float((pred == held_true).mean()),
                    "n_columns": len(column_names),
                    "mean_notes": notes_per_perfume.mean(),
                    "share_no_notes": (notes_per_perfume == 0).mean(),
                }
                per_family = f1_score(held_true, pred, labels=labels, average=None)
                for family, score in zip(labels, per_family):
                    record["f1_" + family] = score
                records.append(record)
    print("done: split", split_name, flush=True)

# 8. Summary: CV mean and std over the 5 folds, next to the one val score
records = pd.DataFrame(records)
cv_part = records[records["split"] != "val"]
val_part = records[records["split"] == "val"]
KEYS = ["family_set", "model", "subset"]
summary = cv_part.groupby(KEYS).agg(
    cv_macro_f1_mean=("macro_f1", "mean"),
    cv_macro_f1_std=("macro_f1", "std"),
    n_columns=("n_columns", "mean"),
    mean_notes=("mean_notes", "mean"),
    share_no_notes=("share_no_notes", "mean"),
).reset_index()
val_columns = ["macro_f1", "accuracy"] + [column for column in val_part.columns if column.startswith("f1_")]
val_summary = val_part[KEYS + val_columns].rename(columns={"macro_f1": "val_macro_f1", "accuracy": "val_accuracy"})
summary = summary.merge(val_summary, on=KEYS)
os.makedirs("reports/figures", exist_ok=True)
summary.to_csv("reports/stages_results.csv", index=False)
records.to_csv("reports/stages_folds.csv", index=False)

# 9. Print one table per family set: subsets in rows, CV and val macro-F1 for each model
subset_order = list(SUBSETS.keys())
for family_set in FAMILY_SETS:
    part = summary[summary["family_set"] == family_set]
    print("\n=== " + family_set + " families: CV macro-F1 mean (std) | val macro-F1 ===")
    table = pd.DataFrame(index=subset_order)
    for model_name in MODELS:
        rows = part[part["model"] == model_name].set_index("subset").loc[subset_order]
        cells = []
        for subset_name in subset_order:
            row = rows.loc[subset_name]
            cells.append(f"{row['cv_macro_f1_mean']:.3f} ({row['cv_macro_f1_std']:.3f}) | {row['val_macro_f1']:.3f}")
        table[model_name] = cells
    print(table.to_string())
    print("\nNotes per subset (" + family_set + ", LogReg columns):")
    notes = part[part["model"] == "logreg"].set_index("subset").loc[subset_order]
    print(notes[["n_columns", "mean_notes", "share_no_notes"]].round(3).to_string())

# 10. Chart for each family set: CV macro-F1 per subset, one bar per model, fold std as error bars
for family_set in FAMILY_SETS:
    part = summary[summary["family_set"] == family_set]
    figure, axis = plt.subplots(figsize=(10, 5))
    bar_width = 0.27
    positions = np.arange(len(subset_order))
    for model_number, model_name in enumerate(MODELS):
        rows = part[part["model"] == model_name].set_index("subset").loc[subset_order]
        axis.bar(positions + (model_number - 1) * bar_width, rows["cv_macro_f1_mean"], bar_width,
                 yerr=rows["cv_macro_f1_std"], capsize=3, label=model_name)
    axis.set_xticks(positions)
    axis.set_xticklabels(subset_order)
    axis.set_title("Experiment 2: macro-F1 per note stage (" + family_set + " families, grouped 5-fold CV)")
    axis.set_xlabel("note stages used as features")
    axis.set_ylabel("CV macro-F1 (bar = mean, line = fold std)")
    axis.legend()
    figure.tight_layout()
    figure.savefig("reports/figures/stages_" + family_set + ".png", dpi=120)
    plt.close(figure)

# 11. Heatmap: val F1 of each family for each subset (LogReg, four families = the main target).
# It shows which stage carries which family. LogReg is used because it has the best macro-F1.
part = summary[(summary["family_set"] == "four") & (summary["model"] == "logreg")]
part = part.set_index("subset").loc[subset_order]
family_columns = ["f1_" + family for family in FOUR_FAMILIES]
grid = part[family_columns].to_numpy()
figure, axis = plt.subplots(figsize=(10, 6))
image = axis.imshow(grid, cmap="viridis", vmin=0, vmax=grid.max(), aspect="auto")
for row in range(grid.shape[0]):
    for column in range(grid.shape[1]):
        axis.text(column, row, f"{grid[row, column]:.2f}", ha="center", va="center", color="white")
axis.set_xticks(range(len(FOUR_FAMILIES)))
axis.set_xticklabels(FOUR_FAMILIES, rotation=30, ha="right")
axis.set_yticks(range(len(subset_order)))
axis.set_yticklabels(subset_order)
axis.set_title("Val F1 per family and note stage (LogReg, four families)")
axis.set_xlabel("family")
axis.set_ylabel("note stages used as features")
figure.colorbar(image, label="val F1")
figure.tight_layout()
figure.savefig("reports/figures/stages_per_family.png", dpi=120)
plt.close(figure)
