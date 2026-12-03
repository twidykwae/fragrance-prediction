"""Multi-label target: a blended perfume can belong to two families. Run from the project root:
python -m src.multilabel   (run src.logreg, src.knn and src.mlp first)

The single-label target forces one family per perfume. But most perfumes are blends.
Here the target is the set of families of the first two accords (column "families").
Example: accords "Woody, Sweet" -> {woody, oriental}. Accords "Woody, Earthy" -> {woody}.

The model gives a yes/no answer for each of the four families.
- LogReg: one yes/no model per family (OneVsRestClassifier).
- kNN and MLP: scikit-learn supports several labels directly.
Each model keeps its best setting from tuning (reports/<model>_val_four.json). We do not tune again.

Scores:
- macro-F1: the F1 of each family (yes/no), then the mean of the four. This is the main score.
- exact match: the share of perfumes where the predicted set is exactly right.
- chance: the same predictions, shuffled between perfumes. It keeps how often the model says each family.
The test set is not used here.
"""

import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from src.family_map import FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import make_folds, make_note_counter, stage_notes

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
STAGES = ["top", "mid", "base"]

# 1. The three models. LogReg answers one family at a time, so it is wrapped.
MODELS = {
    "logreg": OneVsRestClassifier(LogisticRegression(max_iter=3000, random_state=SEED)),
    "knn": KNeighborsClassifier(metric="cosine", algorithm="brute"),
    "mlp": MLPClassifier(early_stopping=True, max_iter=200, random_state=SEED),
}

# 2. Read the best setting of each model from the single-label tuning
best_params = {}
for model_name in MODELS:
    with open("reports/" + model_name + "_val_four.json", encoding="utf-8") as in_file:
        best_params[model_name] = json.load(in_file)["best_params"]
# Inside the wrapper, the LogReg settings are one level deeper: "model__C" -> "model__estimator__C"
logreg_params = {}
for name in best_params["logreg"]:
    logreg_params[name.replace("model__", "model__estimator__")] = best_params["logreg"][name]
best_params["logreg"] = logreg_params

# 3. Load the data
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
val = pd.read_csv("data/processed/val.csv", keep_default_na=False)

# 4. Make the target: the four-family set of each perfume.
# "gourmand; oriental" becomes one family (oriental), because gourmand is part of oriental.
train_sets = []
for families in train["families"]:
    family_set = []
    for family in families.split("; "):
        if SIX_TO_FOUR[family] not in family_set:
            family_set.append(SIX_TO_FOUR[family])
    train_sets.append(family_set)
val_sets = []
for families in val["families"]:
    family_set = []
    for family in families.split("; "):
        if SIX_TO_FOUR[family] not in family_set:
            family_set.append(SIX_TO_FOUR[family])
    val_sets.append(family_set)

# 4a. Turn each set into four 0/1 columns, one per family
binarizer = MultiLabelBinarizer(classes=FOUR_FAMILIES)
y_train = binarizer.fit_transform(train_sets)
y_val = binarizer.transform(val_sets)
print("Families:", FOUR_FAMILIES)
print("Share of train perfumes with each family:", y_train.mean(axis=0).round(3))
print("Share of train perfumes with two families:", round((y_train.sum(axis=1) == 2).mean(), 3))

# 5. The notes and the folds (the same folds as all other scripts)
train_notes = stage_notes(train, STAGES)
val_notes = stage_notes(val, STAGES)
folds = make_folds(train, SEED)
random_numbers = np.random.default_rng(SEED)

# 6. Score each model: CV inside train, then one val score
rows = []
for model_name in MODELS:
    pipeline = Pipeline([("notes", make_note_counter(1)), ("model", MODELS[model_name])])
    pipeline.set_params(**best_params[model_name])
    # 6a. CV inside train: five scores, one per fold
    cv_scores = cross_val_score(pipeline, train_notes, y_train, cv=folds, scoring="f1_macro", n_jobs=-1)
    # 6b. Train on all of train, score one time on val
    pipeline.fit(train_notes, y_train)
    pred = pipeline.predict(val_notes)
    # 6c. Chance: give each perfume the answer of a random other perfume
    shuffled = pred[random_numbers.permutation(len(pred))]
    row = {
        "model": model_name,
        "cv_macro_f1": round(float(cv_scores.mean()), 4),
        "cv_std": round(float(cv_scores.std()), 4),
        "val_macro_f1": round(f1_score(y_val, pred, average="macro"), 4),
        "val_macro_f1_chance": round(f1_score(y_val, shuffled, average="macro"), 4),
        "val_exact_match": round(accuracy_score(y_val, pred), 4),
        "val_exact_match_chance": round(accuracy_score(y_val, shuffled), 4),
        # How many families the model gives per perfume (the truth has about 1.7)
        "val_mean_families_predicted": round(float(pred.sum(axis=1).mean()), 3),
        "val_share_no_family_predicted": round(float((pred.sum(axis=1) == 0).mean()), 3),
    }
    # 6d. The F1 of each family, so that small families are visible
    per_family_f1 = f1_score(y_val, pred, average=None)
    for index in range(len(FOUR_FAMILIES)):
        row["val_f1_" + FOUR_FAMILIES[index]] = round(float(per_family_f1[index]), 4)
    rows.append(row)
    print(row, flush=True)

# 7. Save the table
results = pd.DataFrame(rows)
results.to_csv("reports/multilabel_four.csv", index=False)

# 8. One bar chart: val F1 per family, one bar color per model
columns = []
for family in FOUR_FAMILIES:
    columns.append("val_f1_" + family)
table = results.set_index("model")[columns].T
table.index = FOUR_FAMILIES
axes = table.plot(kind="bar", figsize=(9, 5))
axes.set_title("Multi-label target: val F1 for each family (four families)")
axes.set_xlabel("Family (yes/no answer)")
axes.set_ylabel("Val F1")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/figures/multilabel_four.png", dpi=150)
