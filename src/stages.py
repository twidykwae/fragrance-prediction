"""Experiment 2: which note stage predicts the family best? Run from the project root:
python -m src.stages   (run src.logreg, src.knn and src.mlp first)

We try 7 stage subsets: top, mid, base, each pair, and all three.
Each model keeps its best setting from tuning (reports/<model>_val_four.json).
We do not tune again for each subset: tuning showed that settings matter less than the fold spread.

For each subset and model: grouped 5-fold CV inside train, then one val score.
The test set is not used here.
"""

import json

import matplotlib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.family_map import SIX_TO_FOUR
from src.utils import make_folds, make_note_counter, stage_notes

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
FAMILY_SET = "four"
SUBSETS = {
    "top": ["top"],
    "mid": ["mid"],
    "base": ["base"],
    "top+mid": ["top", "mid"],
    "top+base": ["top", "base"],
    "mid+base": ["mid", "base"],
    "all": ["top", "mid", "base"],
}

# 1. The three models, each with its best setting from tuning
MODELS = {
    "logreg": LogisticRegression(max_iter=3000, random_state=SEED),
    "knn": KNeighborsClassifier(metric="cosine", algorithm="brute"),
    "mlp": MLPClassifier(early_stopping=True, max_iter=200, random_state=SEED),
}
best_params = {}
for model_name in MODELS:
    with open("reports/" + model_name + "_val_" + FAMILY_SET + ".json", encoding="utf-8") as in_file:
        best_params[model_name] = json.load(in_file)["best_params"]

# 2. Load the data and make the target
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
val = pd.read_csv("data/processed/val.csv", keep_default_na=False)
train["target"] = train["family"]
val["target"] = val["family"]
if FAMILY_SET == "four":
    train["target"] = train["family"].map(SIX_TO_FOUR)
    val["target"] = val["family"].map(SIX_TO_FOUR)
folds = make_folds(train, SEED)

# 3. Score every subset with every model
rows = []
for subset_name in SUBSETS:
    train_notes = stage_notes(train, SUBSETS[subset_name])
    val_notes = stage_notes(val, SUBSETS[subset_name])
    for model_name in MODELS:
        pipeline = Pipeline([("notes", make_note_counter(1)), ("model", MODELS[model_name])])
        pipeline.set_params(**best_params[model_name])
        # 3a. CV inside train: five scores, one per fold
        cv_scores = cross_val_score(pipeline, train_notes, train["target"], cv=folds, scoring="f1_macro", n_jobs=-1)
        # 3b. Train on all of train, score one time on val
        pipeline.fit(train_notes, train["target"])
        val_f1 = f1_score(val["target"], pipeline.predict(val_notes), average="macro")
        rows.append({
            "subset": subset_name,
            "model": model_name,
            "cv_macro_f1": round(cv_scores.mean(), 4),
            "cv_std": round(cv_scores.std(), 4),
            "val_macro_f1": round(val_f1, 4),
        })
        print(rows[-1], flush=True)

# 4. Save the table
results = pd.DataFrame(rows)
results.to_csv("reports/stages_" + FAMILY_SET + ".csv", index=False)

# 5. One bar chart: CV macro-F1 per subset, one bar color per model
table = results.pivot(index="subset", columns="model", values="cv_macro_f1")
table = table.loc[list(SUBSETS)]
axes = table.plot(kind="bar", figsize=(9, 5))
axes.set_title("Experiment 2: macro-F1 for each note stage subset (" + FAMILY_SET + " families)")
axes.set_xlabel("Note stages used as features")
axes.set_ylabel("CV macro-F1 (mean of 5 folds)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/figures/stages_" + FAMILY_SET + ".png", dpi=150)
