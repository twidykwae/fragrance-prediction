"""Logistic Regression. Run from the project root: python -m src.logreg

How we choose the setting:
1. 5-fold cross-validation inside TRAIN. Each setting is trained on 4 folds and
   scored on the 5th fold, five times. GridSearchCV does this for us.
2. The setting with the best mean macro-F1 wins.
3. GridSearchCV then trains the winner on all of train. We score it one time on VAL.
The test set is not used here.
"""

import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.family_map import FAMILIES, FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import make_folds, make_note_counter, score_on_val, stage_notes

SEED = 42
# "four" = main target (Michael Edwards families). Change to "six" for the extra analysis.
FAMILY_SET = "four"
STAGES = ["top", "mid", "base"]

# The settings to try. "model__C" means: the C setting of the step called "model".
PARAM_GRID = {
    # Drop notes that fewer than this many train perfumes have
    "notes__min_df": [1, 5, 10, 20],
    # C is the opposite of regularization strength. Small C = simpler model.
    "model__C": [0.01, 0.1, 1, 10],
    # "balanced" gives small families more weight, so the model does not ignore them
    "model__class_weight": [None, "balanced"],
}

# 1. Load the data. keep_default_na=False keeps an empty note stage as "".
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

# 3. Put all notes in one list per perfume ("top_bergamot, mid_rose, ...")
train["notes"] = stage_notes(train, STAGES)
val["notes"] = stage_notes(val, STAGES)

# 4. The same 5 folds for every model. They keep each group in one fold.
folds = make_folds(train, SEED)

# 5. The pipeline: notes -> 0/1 columns -> model.
# The note list is learned again on each fit, so the held-out fold stays unseen.
# We do not scale: every feature is already 0 or 1.
pipeline = Pipeline([
    ("notes", make_note_counter(1)),
    ("model", LogisticRegression(max_iter=3000, random_state=SEED)),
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
cv_table.to_csv("reports/logreg_cv_" + FAMILY_SET + ".csv", index=False)
val_scores["best_params"] = search.best_params_
val_scores["cv_macro_f1"] = round(search.best_score_, 4)
with open("reports/logreg_val_" + FAMILY_SET + ".json", "w", encoding="utf-8") as out_file:
    json.dump(val_scores, out_file, indent=2)
