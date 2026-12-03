"""Final test: score each model ONE time on the test set. Run from the project root:
python -m src.final_test   (run src.logreg, src.knn and src.mlp first)

All choices are final before this script runs. Logistic Regression is the chosen model,
because it has the best val macro-F1. We also score kNN and the MLP, so the report can compare them.
Each model keeps its best setting from tuning (reports/<model>_val_four.json).
Each model trains on train only. So it is the same model that we scored on val.
Do not change any model after you see these scores. Then the test score is no longer honest.
"""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.family_map import FAMILIES, FOUR_FAMILIES, SIX_TO_FOUR
from src.utils import make_note_counter, score_on_val, stage_notes

SEED = 42
FAMILY_SET = "four"
STAGES = ["top", "mid", "base"]

# 1. The three models, each with its best setting from tuning
MODELS = {
    "logreg": LogisticRegression(max_iter=3000, random_state=SEED),
    "knn": KNeighborsClassifier(metric="cosine", algorithm="brute"),
    "mlp": MLPClassifier(early_stopping=True, max_iter=200, random_state=SEED),
}

# 2. Load the data and make the target
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
val = pd.read_csv("data/processed/val.csv", keep_default_na=False)
test = pd.read_csv("data/processed/test.csv", keep_default_na=False)
labels = FAMILIES
for data in [train, val, test]:
    data["target"] = data["family"]
    if FAMILY_SET == "four":
        data["target"] = data["family"].map(SIX_TO_FOUR)
    data["notes"] = stage_notes(data, STAGES)
if FAMILY_SET == "four":
    labels = FOUR_FAMILIES

# 3. Train each model on train, check that val gives the known score, then score test one time
results = {}
for model_name, model in MODELS.items():
    with open("reports/" + model_name + "_val_" + FAMILY_SET + ".json", encoding="utf-8") as in_file:
        best_params = json.load(in_file)["best_params"]
    pipeline = Pipeline([("notes", make_note_counter(1)), ("model", model)])
    pipeline.set_params(**best_params)
    pipeline.fit(train["notes"], train["target"])

    # 3a. Val again: it must match reports/<model>_val_four.json. Else the model is not the same.
    val_macro_f1 = f1_score(val["target"], pipeline.predict(val["notes"]), average="macro")

    # 3b. The test score
    print("\n=== " + model_name + " on TEST ===")
    pred = pipeline.predict(test["notes"])
    # score_on_val prints "Val:" and names its scores "val_...". Here they are TEST scores, so we rename them.
    test_scores = score_on_val(test["target"], pred, labels)
    test_scores["test_macro_f1"] = test_scores.pop("val_macro_f1")
    test_scores["test_accuracy"] = test_scores.pop("val_accuracy")

    # 3c. Chance: the same answers, shuffled between perfumes.
    # It keeps how often the model says each family, but not which perfume gets it.
    random_generator = np.random.default_rng(SEED)
    shuffled = random_generator.permutation(pred)
    test_scores["test_macro_f1_chance"] = round(f1_score(test["target"], shuffled, average="macro"), 4)
    test_scores["test_accuracy_chance"] = round(accuracy_score(test["target"], shuffled), 4)
    test_scores["val_macro_f1_check"] = round(val_macro_f1, 4)
    test_scores["best_params"] = best_params
    results[model_name] = test_scores

# 4. Summary table: val (known) next to test (new)
summary = []
for model_name in MODELS:
    summary.append({
        "model": model_name,
        "val_macro_f1": results[model_name]["val_macro_f1_check"],
        "test_macro_f1": results[model_name]["test_macro_f1"],
        "test_accuracy": results[model_name]["test_accuracy"],
        "test_macro_f1_chance": results[model_name]["test_macro_f1_chance"],
    })
summary = pd.DataFrame(summary)
print("\n=== Summary (" + FAMILY_SET + " families): val (known) and test (new) ===")
print(summary.to_string(index=False))

# 5. Save everything for the report
summary.to_csv("reports/final_test_" + FAMILY_SET + ".csv", index=False)
with open("reports/final_test_" + FAMILY_SET + ".json", "w", encoding="utf-8") as out_file:
    json.dump(results, out_file, indent=2)
