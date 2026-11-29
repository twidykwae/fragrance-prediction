"""Training curves: train and validation score per epoch or per training size.
Run from the project root: python -m src.training_curves

One chart per model. FAMILY_SET picks the target ("four" = main, "six" = finer split). Left panel = macro-F1 score, right panel = error (1 - score).
Solid lines = normal macro-F1 (top-1). Dashed lines = top-2 macro-F1 (first or second family is right).
- MLP: x = epochs. We train one epoch at a time and score train and val after each epoch.
  No early stopping here, so we can see what happens after the best epoch.
- LogReg and kNN: x = number of train rows (learning curve). LogReg's solver does not work in
  epochs, and kNN does not train at all (it only stores the train perfumes).
- kNN train score: each train perfume is left out of its own vote. Else it finds itself
  (distance 0) and the train score is always near 1.
All models use the best CV setting. Train = data/processed/train.csv, validation = val.csv.
The test set is not used here.
"""

import os

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier

from src.family_map import FAMILIES, FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import build_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
STAGES = ["top", "mid", "base"]
EPOCHS = 60
FRACTIONS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
# The main target is the four Michael Edwards families. Set "six" for the finer split.
FAMILY_SET = "four"

# Best CV setting of each model for this target. Six-family files keep the old names.
if FAMILY_SET == "four":
    LABELS = FOUR_FAMILIES
    KNN_MIN_COUNT = 10
    MLP_MIN_COUNT = 5
    MLP_HIDDEN = (64,)
    MLP_ALPHA = 0.01
    SUFFIX = "_four"
else:
    LABELS = FAMILIES
    KNN_MIN_COUNT = 20
    MLP_MIN_COUNT = 1
    MLP_HIDDEN = (128,)
    MLP_ALPHA = 0.1
    SUFFIX = ""

# 1. Load the data
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
val = pd.read_csv("data/processed/val.csv", keep_default_na=False)
# 1b. Four families: change the target and the family ranking (for top-2).
# "oriental; gourmand" becomes only "oriental", so the second family is the next DIFFERENT one.
if FAMILY_SET == "four":
    for data in [train, val]:
        data["family"] = data["family"].map(SIX_TO_FOUR)
        new_rankings = []
        for ranking in data["family_ranking"]:
            four = []
            for family in ranking.split("; "):
                if SIX_TO_FOUR[family] not in four:
                    four.append(SIX_TO_FOUR[family])
            new_rankings.append("; ".join(four))
        data["family_ranking"] = new_rankings
os.makedirs("reports/figures", exist_ok=True)

# 2. We keep every set of answers first, and score them all in step 5.
# One item = (model, x value, "train" or "val", the rows that were asked, the answers).
answer_sets = []

# 3. MLP: train one epoch at a time, with the best setting
X_train, X_val, column_names = build_features(train, val, STAGES, MLP_MIN_COUNT)
model = MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, alpha=MLP_ALPHA, random_state=SEED)
for epoch in range(1, EPOCHS + 1):
    # partial_fit = one more pass over the train data
    model.partial_fit(X_train, train["family"], classes=LABELS)
    answer_sets.append(("mlp", epoch, "train", train, model.predict(X_train)))
    answer_sets.append(("mlp", epoch, "val", val, model.predict(X_val)))
print("done: MLP epochs", flush=True)

# 4. Learning curves: LogReg and kNN on more and more train rows
for fraction in FRACTIONS:
    part = train
    if fraction < 1.0:
        part = train.sample(frac=fraction, random_state=SEED)

    # 4a. LogReg: best setting C 0.1, balanced, all notes
    X_part, X_val, column_names = build_features(part, val, STAGES, 1)
    model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000, random_state=SEED)
    model.fit(X_part, part["family"])
    answer_sets.append(("logreg", len(part), "train", part, model.predict(X_part)))
    answer_sets.append(("logreg", len(part), "val", val, model.predict(X_val)))

    # 4b. kNN: best setting jaccard, k 21, distance votes
    X_part, X_val, column_names = build_features(part, val, STAGES, KNN_MIN_COUNT)
    search = X_part.toarray().astype(bool)
    finder = NearestNeighbors(n_neighbors=22, metric="jaccard", algorithm="brute", n_jobs=-1)
    finder.fit(search)
    part_families = part["family"].to_numpy(dtype=str)
    # Train: ask for 22 neighbors and drop the first one (the perfume itself). Val: the first 21.
    for name, ask, asked_rows, first in [("train", search, part, 1), ("val", X_val.toarray().astype(bool), val, 0)]:
        distances, neighbors = finder.kneighbors(ask)
        distances = distances[:, first:first + 21]
        neighbors = neighbors[:, first:first + 21]
        # Near neighbors get a bigger vote. The tiny number stops a division by zero.
        vote = 1 / (distances + 1e-9)
        totals = np.zeros((len(ask), len(LABELS)))
        for column, family in enumerate(LABELS):
            totals[:, column] = (vote * (part_families[neighbors] == family)).sum(axis=1)
        answer_sets.append(("knn", len(part), name, asked_rows, np.array(LABELS)[totals.argmax(axis=1)]))
    print("done: fraction", fraction, flush=True)

# 5. Score every set of answers: normal macro-F1 (top-1) and top-2 macro-F1.
# Top-2: when the answer is the first or second family, the answer counts as the true family.
scores = []
for model_name, x_value, split, asked_rows, answers in answer_sets:
    true = asked_rows["family"].to_numpy(dtype=str)
    lenient = []
    for answer, ranking in zip(answers, asked_rows["family_ranking"]):
        families = ranking.split("; ")
        if answer in families[:2]:
            lenient.append(answer)
        else:
            lenient.append(families[0])
    scores.append({"model": model_name, "x": x_value, "split": split,
                   "top1": f1_score(true, answers, average="macro"),
                   "top2": f1_score(lenient, answers, average="macro")})
scores = pd.DataFrame(scores)
scores.to_csv("reports/training_curves" + SUFFIX + ".csv", index=False)

# 6. Print the curves, and the MLP epoch with the best validation score
mlp_val = scores[(scores["model"] == "mlp") & (scores["split"] == "val")]
best_epoch = int(mlp_val.loc[mlp_val["top1"].idxmax(), "x"])
print("MLP: best validation macro-F1", round(mlp_val["top1"].max(), 3), "at epoch", best_epoch)
for model_name in ["mlp", "logreg", "knn"]:
    part = scores[scores["model"] == model_name]
    table = part.pivot(index="x", columns="split", values=["top1", "top2"])
    print("\n=== " + model_name + " ===")
    print(table.round(3).to_string())

# 7. One chart per model: score panel and error panel, train and validation lines
CHARTS = [
    ("mlp", "epoch", "MLP: train vs validation per epoch", "curve_mlp_epochs.png",
     "Best validation macro-F1 at epoch " + str(best_epoch) + ". After it, train keeps rising but validation does not."),
    ("logreg", "train rows", "LogReg: learning curve", "curve_logreg_size.png",
     "Validation stops rising near the end: more data of the same kind helps only a little."),
    ("knn", "train rows", "kNN: learning curve", "curve_knn_size.png",
     "Train score leaves each perfume out of its own vote. kNN does not train: it stores the rows."),
]
for model_name, x_label, title, file_name, note in CHARTS:
    part = scores[scores["model"] == model_name]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, score_or_error in zip(axes, ["score", "error"]):
        for split, color, label in [("train", "tab:blue", "train"), ("val", "tab:orange", "validation")]:
            line = part[part["split"] == split]
            top1 = line["top1"]
            top2 = line["top2"]
            if score_or_error == "error":
                top1 = 1 - top1
                top2 = 1 - top2
            axis.plot(line["x"], top1, "-", color=color, label=label + " (macro-F1)")
            axis.plot(line["x"], top2, "--", color=color, label=label + " (top-2 macro-F1)")
        axis.set_xlabel(x_label)
        axis.set_ylabel("macro-F1 " + score_or_error + " (" + FAMILY_SET + " families)")
        axis.set_ylim(0, 1)
        axis.set_title(title + " (" + score_or_error + ")")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.text(0.5, 0.005, note, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig("reports/figures/" + file_name.replace(".png", SUFFIX + ".png"), dpi=120)
    plt.close(figure)
