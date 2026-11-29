"""k-Nearest Neighbors. Run from the project root: python -m src.knn

kNN finds the k train perfumes nearest to a perfume. They vote on the family.
Tuning works the same as in src/logreg.py (GridSearchCV, 5 folds inside train).

Choices:
- Distance = cosine. It compares the share of notes in common, so a perfume with
  many notes is not far from everything. Earlier runs: cosine and Jaccard tied
  (gap < 0.004), Euclidean was clearly worse. Cosine is fast on sparse data.
- No scaling: every feature is already 0 or 1.
- No class weights. The weak recall of small families is a finding (research question 3).
"""

import json

import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.family_map import FAMILIES, FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import make_folds, make_note_counter, score_on_val, stage_notes

SEED = 42
FAMILY_SET = "four"
STAGES = ["top", "mid", "base"]

PARAM_GRID = {
    "notes__min_df": [1, 5, 10, 20],
    # Odd k values give fewer ties in the vote
    "model__n_neighbors": [5, 11, 21, 41, 81],
    # "distance": near neighbors get a bigger vote than far neighbors
    "model__weights": ["uniform", "distance"],
}

# 1. Load the data
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
val = pd.read_csv("data/processed/val.csv", keep_default_na=False)

# 2. Make the target column
labels = FAMILIES
train["target"] = train["family"]
val["target"] = val["family"]
if FAMILY_SET == "four":
    labels = FOUR_FAMILIES
    train["target"] = train["family"].map(SIX_TO_FOUR)
    val["target"] = val["family"].map(SIX_TO_FOUR)

# 3. Put all notes in one list per perfume
train["notes"] = stage_notes(train, STAGES)
val["notes"] = stage_notes(val, STAGES)

# 4. The same 5 folds for every model
folds = make_folds(train, SEED)

# 5. The pipeline: notes -> 0/1 columns -> kNN.
# "brute" compares with every train perfume. It is the method that works with cosine.
pipeline = Pipeline([
    ("notes", make_note_counter(1)),
    ("model", KNeighborsClassifier(metric="cosine", algorithm="brute")),
])

# 6. Try every setting with cross-validation, then refit the winner on all of train
search = GridSearchCV(pipeline, PARAM_GRID, cv=folds, scoring="f1_macro", n_jobs=-1)
search.fit(train["notes"], train["target"])
print("Best setting:", search.best_params_)
print("Best CV macro-F1:", round(search.best_score_, 4))

# 7. Score the winner one time on val
pred = search.predict(val["notes"])
val_scores = score_on_val(val["target"], pred, labels)

# 8. Save the CV table and the val scores for the report
cv_table = pd.DataFrame(search.cv_results_)
cv_table = cv_table[["params", "mean_test_score", "std_test_score"]]
cv_table = cv_table.sort_values("mean_test_score", ascending=False)
cv_table.to_csv("reports/knn_cv_" + FAMILY_SET + ".csv", index=False)
val_scores["best_params"] = search.best_params_
val_scores["cv_macro_f1"] = round(search.best_score_, 4)
with open("reports/knn_val_" + FAMILY_SET + ".json", "w", encoding="utf-8") as out_file:
    json.dump(val_scores, out_file, indent=2)
