"""Bias-variance analysis. Run from the project root: python -m src.bias_variance

Two kinds of curves, both with the same grouped 5 folds inside TRAIN.
FAMILY_SET picks the target: "four" (main, Michael Edwards wheel) or "six" (finer split).

1. Validation curves: change ONE complexity setting, keep the rest at the best CV setting.
   - LogReg: C (small C = simple model)
   - kNN: k (big k = simple model, k = 1 = most complex)
   - MLP: hidden units, alpha (big alpha = simple), and training epochs without early stopping
   We score each setting on the 4 fit folds (train score) and on the held fold (CV score).
2. Learning curves: train on 10% ... 100% of the fit folds, with the best setting.

How to read them:
- Train and CV both low, with a small gap: high BIAS (or label noise). More data will not help.
- Train high, CV much lower: high VARIANCE (overfitting). More data or more regularization helps.
- If train stays low even for the most complex model, the limit is the labels, not the model.

kNN note: with distance weights, a train perfume is its own nearest neighbor and always wins.
So the kNN curves use uniform votes. Then k = 1 shows pure memorizing (train score near 1).
The test set is not used here.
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

# A run with a fixed number of epochs stops before it converges. That is the point here.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
STAGES = ["top", "mid", "base"]
# The main target is the four Michael Edwards families. Set "six" for the finer split.
FAMILY_SET = "four"

# 1. The best CV setting of each model for this target (from src/logreg.py, src/knn.py, src/mlp.py).
# Six-family results keep the old file names. Four-family files end in "_four".
if FAMILY_SET == "four":
    LABELS = FOUR_FAMILIES
    KNN_MIN_COUNT = 10
    MLP_MIN_COUNT = 5
    MLP_HIDDEN = 64
    MLP_ALPHA = 0.01
    SUFFIX = "_four"
else:
    LABELS = FAMILIES
    KNN_MIN_COUNT = 20
    MLP_MIN_COUNT = 1
    MLP_HIDDEN = 128
    MLP_ALPHA = 0.1
    SUFFIX = ""

# 1b. The curves. Each point is (curve name, model, setting name, setting value, min_count, fraction).
# The other settings stay at the best CV setting. LogReg is C 0.1, balanced, min_count 1 for both targets.
POINTS = []
for C in [0.001, 0.01, 0.1, 1, 10, 100]:
    POINTS.append(("logreg_C", "logreg", "C", C, 1, 1.0))
for k in [1, 5, 21, 81, 201]:
    POINTS.append(("knn_k", "knn", "k", k, KNN_MIN_COUNT, 1.0))
for hidden in [8, 32, 128, 512]:
    POINTS.append(("mlp_hidden", "mlp", "hidden", hidden, MLP_MIN_COUNT, 1.0))
for alpha in [10, 1, 0.1, 0.01, 0.0001]:
    POINTS.append(("mlp_alpha", "mlp", "alpha", alpha, MLP_MIN_COUNT, 1.0))
for epochs in [2, 5, 10, 20, 50]:
    POINTS.append(("mlp_epochs", "mlp", "epochs", epochs, MLP_MIN_COUNT, 1.0))
for fraction in [0.1, 0.25, 0.5, 0.75, 1.0]:
    POINTS.append(("learning_logreg", "logreg", "fraction", fraction, 1, fraction))
    POINTS.append(("learning_knn", "knn", "fraction", fraction, KNN_MIN_COUNT, fraction))
    POINTS.append(("learning_mlp", "mlp", "fraction", fraction, MLP_MIN_COUNT, fraction))

# 2. Load train and make the same 5 folds as the model scripts
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
folds = make_folds(train, SEED)
# Change the target AFTER the folds, so the folds are the same as in tuning
if FAMILY_SET == "four":
    train["family"] = train["family"].map(SIX_TO_FOUR)

records = []
for fold_number, (fit_rows, held_rows) in enumerate(folds):
    fit_all = train.iloc[fit_rows]
    held_part = train.iloc[held_rows]
    held_true = held_part["family"].to_numpy(dtype=str)
    # Features and kNN neighbors are the same for many points, so we keep them
    feature_cache = {}
    neighbor_cache = {}
    for curve, model_name, setting, value, min_count, fraction in POINTS:
        # 3. Take a part of the fit folds (learning curves). The seed keeps it the same.
        fit_part = fit_all
        if fraction < 1.0:
            fit_part = fit_all.sample(frac=fraction, random_state=SEED)
        fit_true = fit_part["family"].to_numpy(dtype=str)

        # 4. Note columns from the fit part only (no leakage)
        key = (fraction, min_count)
        if key not in feature_cache:
            feature_cache[key] = build_features(fit_part, held_part, STAGES, min_count)
        X_fit, X_held, column_names = feature_cache[key]

        # 5. Train the model and predict the fit part and the held fold
        if model_name == "logreg":
            C = 0.1
            if setting == "C":
                C = value
            model = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=SEED)
            model.fit(X_fit, fit_true)
            fit_pred = model.predict(X_fit)
            held_pred = model.predict(X_held)
        elif model_name == "mlp":
            hidden = MLP_HIDDEN
            alpha = MLP_ALPHA
            early_stopping = True
            max_iter = 200
            if setting == "hidden":
                hidden = value
            if setting == "alpha":
                alpha = value
            if setting == "epochs":
                # No early stopping: the model trains for exactly this many epochs
                early_stopping = False
                max_iter = value
            model = MLPClassifier(hidden_layer_sizes=(hidden,), alpha=alpha, early_stopping=early_stopping,
                                  max_iter=max_iter, random_state=SEED)
            model.fit(X_fit, fit_true)
            fit_pred = model.predict(X_fit)
            held_pred = model.predict(X_held)
        else:
            # 5a. kNN: find the 201 nearest fit perfumes one time, then vote for each k.
            # A fit perfume finds itself first (distance 0), as a normal kNN train score does.
            if key not in neighbor_cache:
                search = X_fit.toarray().astype(bool)
                finder = NearestNeighbors(n_neighbors=201, metric="jaccard", algorithm="brute", n_jobs=-1)
                finder.fit(search)
                fit_neighbors = finder.kneighbors(search, return_distance=False)
                held_neighbors = finder.kneighbors(X_held.toarray().astype(bool), return_distance=False)
                neighbor_cache[key] = (fit_neighbors, held_neighbors)
            fit_neighbors, held_neighbors = neighbor_cache[key]
            k = 21
            if setting == "k":
                k = value
            predictions = []
            for neighbors in [fit_neighbors, held_neighbors]:
                neighbor_families = fit_true[neighbors[:, :k]]
                votes = np.zeros((len(neighbors), len(LABELS)))
                for column, family in enumerate(LABELS):
                    votes[:, column] = (neighbor_families == family).sum(axis=1)
                predictions.append(np.array(LABELS)[votes.argmax(axis=1)])
            fit_pred = predictions[0]
            held_pred = predictions[1]

        # 6. Keep the train score and the CV score of this point
        records.append({
            "curve": curve,
            "model": model_name,
            "setting": setting,
            "value": value,
            "fold": fold_number,
            "train_rows": len(fit_part),
            "train_macro_f1": f1_score(fit_true, fit_pred, average="macro"),
            "cv_macro_f1": f1_score(held_true, held_pred, average="macro"),
        })
    print("done: fold", fold_number, flush=True)

# 7. Mean and spread over the 5 folds
records = pd.DataFrame(records)
summary = records.groupby(["curve", "model", "setting", "value"]).agg(
    train_rows=("train_rows", "mean"),
    train_mean=("train_macro_f1", "mean"),
    train_std=("train_macro_f1", "std"),
    cv_mean=("cv_macro_f1", "mean"),
    cv_std=("cv_macro_f1", "std"),
).reset_index()
summary["gap"] = summary["train_mean"] - summary["cv_mean"]
os.makedirs("reports/figures", exist_ok=True)
summary.to_csv("reports/bias_variance" + SUFFIX + ".csv", index=False)
for curve in summary["curve"].unique():
    print("\n=== " + curve + " ===")
    part = summary[summary["curve"] == curve]
    print(part[["value", "train_rows", "train_mean", "cv_mean", "cv_std", "gap"]].round(3).to_string(index=False))

# 8. Charts: train (dashed) and CV (solid) macro-F1 for each curve, with the fold spread
TITLES = {
    "logreg_C": ("LogReg: C (right = more complex)", "C", True),
    "knn_k": ("kNN: k (left = more complex)", "k", True),
    "mlp_hidden": ("MLP: hidden units (right = more complex)", "hidden units", True),
    "mlp_alpha": ("MLP: alpha (left = more complex)", "alpha", True),
    "mlp_epochs": ("MLP: epochs, no early stopping", "epochs", True),
    "learning_logreg": ("Learning curve: LogReg", "train rows", False),
    "learning_knn": ("Learning curve: kNN", "train rows", False),
    "learning_mlp": ("Learning curve: MLP", "train rows", False),
}
for figure_name, curves in [("validation_curves", ["logreg_C", "knn_k", "mlp_hidden", "mlp_alpha", "mlp_epochs"]),
                            ("learning_curves", ["learning_logreg", "learning_knn", "learning_mlp"])]:
    figure, axes = plt.subplots(1, len(curves), figsize=(4.5 * len(curves), 4))
    for axis, curve in zip(axes, curves):
        part = summary[summary["curve"] == curve]
        title, x_label, log_x = TITLES[curve]
        x = part["value"]
        if curve.startswith("learning"):
            x = part["train_rows"]
        axis.plot(x, part["train_mean"], "o--", label="train")
        axis.fill_between(x, part["train_mean"] - part["train_std"], part["train_mean"] + part["train_std"], alpha=0.2)
        axis.plot(x, part["cv_mean"], "o-", label="validation (held CV fold)")
        axis.fill_between(x, part["cv_mean"] - part["cv_std"], part["cv_mean"] + part["cv_std"], alpha=0.2)
        if log_x:
            axis.set_xscale("log")
        axis.set_title(title)
        axis.set_xlabel(x_label)
        axis.set_ylabel("macro-F1 (" + FAMILY_SET + " families)")
        axis.set_ylim(0, 1)
        axis.legend()
    figure.tight_layout()
    figure.savefig("reports/figures/" + figure_name + SUFFIX + ".png", dpi=120)
    plt.close(figure)
