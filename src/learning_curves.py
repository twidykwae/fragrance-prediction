"""Experiment 4: learning curves. Does more training data help? Run from the project root:
python -m src.learning_curves   (run src.logreg, src.knn and src.mlp first)

Each model keeps its best setting from tuning. We train it on a growing share of
each CV fit part (10% ... 100%) and score it on the held-out fold.
- Train and validation lines far apart: the model overfits (high variance).
- Both lines low and close: the model underfits, or the data has a limit.
- Validation still rising at 100%: more data would help.
"""

import json
import warnings

import matplotlib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.family_map import SIX_TO_FOUR
from src.utils import make_folds, make_note_counter, stage_notes

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
FAMILY_SET = "four"
TRAIN_SHARES = [0.1, 0.25, 0.5, 0.75, 1.0]

# 1. The three models, each with its best setting from tuning
MODELS = {
    "logreg": LogisticRegression(max_iter=3000, random_state=SEED),
    "knn": KNeighborsClassifier(metric="cosine", algorithm="brute"),
    "mlp": MLPClassifier(early_stopping=True, max_iter=200, random_state=SEED),
}

# 2. Load train only. Val and test are not used here.
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
train["target"] = train["family"]
if FAMILY_SET == "four":
    train["target"] = train["family"].map(SIX_TO_FOUR)
train_notes = stage_notes(train, ["top", "mid", "base"])
folds = make_folds(train, SEED)

# 3. One learning curve per model
rows = []
for model_name in MODELS:
    with open("reports/" + model_name + "_val_" + FAMILY_SET + ".json", encoding="utf-8") as in_file:
        best = json.load(in_file)["best_params"]
    pipeline = Pipeline([("notes", make_note_counter(1)), ("model", MODELS[model_name])])
    pipeline.set_params(**best)
    # shuffle=True takes a random share of rows, not the first rows of the file
    sizes, train_scores, held_scores = learning_curve(
        pipeline, train_notes, train["target"], cv=folds, train_sizes=TRAIN_SHARES,
        scoring="f1_macro", shuffle=True, random_state=SEED, n_jobs=-1)
    for i in range(len(sizes)):
        rows.append({
            "model": model_name,
            "train_rows": int(sizes[i]),
            "train_macro_f1": round(np.mean(train_scores[i]), 4),
            "validation_macro_f1": round(np.mean(held_scores[i]), 4),
        })
    print(model_name, "done", flush=True)

# 4. Save the table
results = pd.DataFrame(rows)
results.to_csv("reports/learning_curves_" + FAMILY_SET + ".csv", index=False)
print(results.to_string(index=False))

# 5. One chart per model: train line and validation line.
# kNN train score is near 1 by design: each train perfume is its own nearest neighbor.
for model_name in MODELS:
    part = results[results["model"] == model_name]
    plt.figure(figsize=(6, 4))
    plt.plot(part["train_rows"], part["train_macro_f1"], marker="o", label="train")
    plt.plot(part["train_rows"], part["validation_macro_f1"], marker="o", label="validation (CV)")
    plt.title("Learning curve: " + model_name + " (" + FAMILY_SET + " families)")
    plt.xlabel("Number of training perfumes")
    plt.ylabel("Macro-F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/learning_" + model_name + "_" + FAMILY_SET + ".png", dpi=150)
    plt.close()
