"""MLP (a small neural network). Run from the project root: python -m src.mlp

Tuning works the same as in src/logreg.py (GridSearchCV, 5 folds inside train).

Choices:
- hidden_layer_sizes sets the size of the network. (64,) = one layer of 64 units.
  A bigger network can learn more, but it can also overfit.
- alpha is the regularization. A bigger alpha keeps the weights small (simpler model).
- early_stopping: the MLP keeps 10% of its training rows aside. It stops when the
  score on that part stops getting better. Earlier runs: it stops after about 15 epochs.
- No scaling (features are 0 or 1). No class weights (MLPClassifier has none).
- random_state = SEED, so the random start weights are the same in every run.
"""

import json
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.family_map import FAMILIES, FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import make_folds, make_note_counter, score_on_val, stage_notes

# Early stopping can end training before the "converged" check. That is expected.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
FAMILY_SET = "four"
STAGES = ["top", "mid", "base"]

PARAM_GRID = {
    "notes__min_df": [1, 5, 20],
    "model__hidden_layer_sizes": [(64,), (128,)],
    "model__alpha": [0.001, 0.01, 0.1],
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

# 5. The pipeline: notes -> 0/1 columns -> MLP
pipeline = Pipeline([
    ("notes", make_note_counter(1)),
    ("model", MLPClassifier(early_stopping=True, max_iter=200, random_state=SEED)),
])

# 6. Try every setting with cross-validation, then refit the winner on all of train
search = GridSearchCV(pipeline, PARAM_GRID, cv=folds, scoring="f1_macro", n_jobs=-1)
search.fit(train["notes"], train["target"])
print("Best setting:", search.best_params_)
print("Best CV macro-F1:", round(search.best_score_, 4))

# 7. Score the winner one time on val
pred = search.predict(val["notes"])
val_scores = score_on_val(val["target"], pred, labels)

# 8. Save the CV table and the val scores for the report.
# A tuple such as (64,) is saved as the list [64]. MLPClassifier accepts both.
cv_table = pd.DataFrame(search.cv_results_)
cv_table = cv_table[["params", "mean_test_score", "std_test_score"]]
cv_table = cv_table.sort_values("mean_test_score", ascending=False)
cv_table.to_csv("reports/mlp_cv_" + FAMILY_SET + ".csv", index=False)
val_scores["best_params"] = search.best_params_
val_scores["cv_macro_f1"] = round(search.best_score_, 4)
with open("reports/mlp_val_" + FAMILY_SET + ".json", "w", encoding="utf-8") as out_file:
    json.dump(val_scores, out_file, indent=2)
