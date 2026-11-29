"""Train and validation ERROR against each hyperparameter. Run from the project root:
python -m src.error_curves

This script trains nothing. It reads reports/bias_variance.csv (made by src.bias_variance).
Error = 1 - macro-F1. FAMILY_SET picks the target ("four" = main, "six" = finer split). Validation = the held fold of the grouped 5-fold CV in train.

Every chart puts "more complex" on the right. So kNN k and MLP alpha have a reversed x axis.
How to read a chart:
- Left side, both errors high and close: underfitting (high bias).
- Right side, train error falls but validation error stays or rises: overfitting (high variance).
- The best setting is where validation error is lowest (the dotted line).
- If validation error is flat everywhere, the setting does not matter. The limit is somewhere else.
"""

import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# The main target is the four Michael Edwards families. Set "six" for the finer split.
FAMILY_SET = "four"
SUFFIX = "_four"
if FAMILY_SET == "six":
    SUFFIX = ""

# 1. Load the saved train and CV scores and turn them into errors.
# The fold spread (std) is the same for a score and its error.
summary = pd.read_csv("reports/bias_variance" + SUFFIX + ".csv")
summary["train_error"] = 1 - summary["train_mean"]
summary["val_error"] = 1 - summary["cv_mean"]

# 2. One entry per chart: curve name, title, x label, log x axis, reversed x axis, file name.
# Reversed means a SMALL value is the complex model (small k, small alpha).
CHARTS = [
    ("logreg_C", "Logistic Regression: C", "C (inverse regularization)", True, False, "error_logreg_C"),
    ("knn_k", "kNN: k (number of neighbors)", "k (reversed: small k = complex)", True, True, "error_knn_k"),
    ("mlp_hidden", "MLP: hidden units", "hidden units (one layer)", True, False, "error_mlp_hidden"),
    ("mlp_alpha", "MLP: alpha (L2 penalty)", "alpha (reversed: small alpha = complex)", True, True, "error_mlp_alpha"),
    ("mlp_epochs", "MLP: training epochs (no early stopping)", "epochs", True, False, "error_mlp_epochs"),
    ("learning_logreg", "Learning curve: Logistic Regression", "train rows", False, False, "error_learning_logreg"),
    ("learning_knn", "Learning curve: kNN", "train rows", False, False, "error_learning_knn"),
    ("learning_mlp", "Learning curve: MLP", "train rows", False, False, "error_learning_mlp"),
]
os.makedirs("reports/figures", exist_ok=True)

# 3. One chart per hyperparameter, plus all of them side by side in one overview figure
overview, overview_axes = plt.subplots(2, 4, figsize=(20, 9))
overview_axes = overview_axes.flatten()
for chart_number, (curve, title, x_label, log_x, reverse_x, file_name) in enumerate(CHARTS):
    part = summary[summary["curve"] == curve].sort_values("value")
    x = part["value"]
    if curve.startswith("learning"):
        x = part["train_rows"]
    # The best setting is the one with the lowest validation error
    best_row = part.loc[part["val_error"].idxmin()]
    best_x = best_row["value"]
    if curve.startswith("learning"):
        best_x = best_row["train_rows"]

    single_figure, single_axis = plt.subplots(figsize=(7, 5))
    for axis in [single_axis, overview_axes[chart_number]]:
        # 3a. Train error (dashed) and validation error (solid), with the fold spread as a band
        axis.plot(x, part["train_error"], "o--", color="tab:blue", label="train error")
        axis.fill_between(x, part["train_error"] - part["train_std"], part["train_error"] + part["train_std"],
                          color="tab:blue", alpha=0.15)
        axis.plot(x, part["val_error"], "o-", color="tab:orange", label="validation error")
        axis.fill_between(x, part["val_error"] - part["cv_std"], part["val_error"] + part["cv_std"],
                          color="tab:orange", alpha=0.15)
        # 3b. Mark the lowest validation error
        axis.axvline(best_x, color="gray", linestyle=":", label="lowest validation error")
        if log_x:
            axis.set_xscale("log")
        if reverse_x:
            axis.invert_xaxis()
        axis.set_title(title)
        axis.set_xlabel(x_label)
        axis.set_ylabel("error = 1 - macro-F1 (" + FAMILY_SET + " families)")
        axis.set_ylim(0, 1)
        axis.legend(fontsize=8)
    # 3c. Arrow text so a reader knows which side is the complex model
    if not curve.startswith("learning"):
        single_axis.text(0.02, 0.03, "<- simpler", transform=single_axis.transAxes, color="gray")
        single_axis.text(0.80, 0.03, "more complex ->", transform=single_axis.transAxes, color="gray")
    single_figure.tight_layout()
    single_figure.savefig("reports/figures/" + file_name + SUFFIX + ".png", dpi=120)
    plt.close(single_figure)

overview.suptitle("Train vs validation error (" + FAMILY_SET + " families, grouped 5-fold CV inside train)")
overview.tight_layout()
overview.savefig("reports/figures/error_curves_overview" + SUFFIX + ".png", dpi=110)
plt.close(overview)

# 4. Print the table behind the charts: error and gap per setting
for curve, title, x_label, log_x, reverse_x, file_name in CHARTS:
    part = summary[summary["curve"] == curve].sort_values("value")
    part = part.copy()
    part["gap"] = part["val_error"] - part["train_error"]
    print("\n=== " + title + " ===")
    print(part[["value", "train_rows", "train_error", "val_error", "cv_std", "gap"]].round(3).to_string(index=False))
