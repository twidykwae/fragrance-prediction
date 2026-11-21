"""Top-k check: are the mistakes near-misses? Run from the project root: python -m src.topk

Most perfumes are a blend. 77% have accords from two or more families in their first two
mapped accords. The target only keeps the first family. So a "wrong" answer can still be
the second family of the perfume.

What we do:
1. Train each model again with its best setting from CV (reports/<model>_val.json).
2. Predict VAL. The model still gives one family per perfume. Nothing new is learned.
3. Grade the same answer three ways:
   - top-1: the answer is the first family (this is the normal accuracy)
   - top-2: the answer is the first or the second family of the perfume
   - top-3: the answer is one of the first three families
4. Compare each score with a chance score. For the chance score we shuffle the model's
   answers between perfumes. This keeps how often the model says each family, but
   removes the link to the notes. If the model beats chance by much more at top-2 than
   at top-1, its mistakes are mostly near-misses.

Top-3 is easy to pass by luck (3 of 6 families), so its chance score is high. Look at the gap.
The family ranking comes from Main_Accords. It is used only to grade, never as a feature.
The test set is not used here.
"""

import json
import os

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from src.family_map import SIX_TO_FOUR
from src.utils import build_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
STAGES = ["top", "mid", "base"]
MODELS = ["logreg", "knn", "mlp"]
FAMILY_SETS = ["six", "four"]
TOP_K = [1, 2, 3]

# 1. Load the data. keep_default_na=False keeps an empty note stage as "".
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
val = pd.read_csv("data/processed/val.csv", keep_default_na=False)

# 2. Make the target and the family ranking for each family set.
# For "four", gourmand becomes oriental, so "oriental; gourmand" becomes only "oriental".
train["family_six"] = train["family"]
train["family_four"] = train["family"].map(SIX_TO_FOUR)
val["family_six"] = val["family"]
val["family_four"] = val["family"].map(SIX_TO_FOUR)
val_ranking = {"six": [], "four": []}
for ranking in val["family_ranking"]:
    six = ranking.split("; ")
    four = []
    for family in six:
        if SIX_TO_FOUR[family] not in four:
            four.append(SIX_TO_FOUR[family])
    val_ranking["six"].append(six)
    val_ranking["four"].append(four)
# 2a. The same rankings for train, so that we can compare train and val (overfitting check)
train_ranking = {"six": [], "four": []}
for ranking in train["family_ranking"]:
    six = ranking.split("; ")
    four = []
    for family in six:
        if SIX_TO_FOUR[family] not in four:
            four.append(SIX_TO_FOUR[family])
    train_ranking["six"].append(six)
    train_ranking["four"].append(four)

# 3. How many perfumes have a second family at all (top-2 cannot help the others)
for family_set in FAMILY_SETS:
    has_second = np.mean([len(ranking) >= 2 for ranking in val_ranking[family_set]])
    print(family_set, "families: val perfumes with a second family:", round(has_second, 3))

rows = []
per_family_rows = []
rng = np.random.default_rng(SEED)
for model_name in MODELS:
    with open("reports/" + model_name + "_val.json", encoding="utf-8") as in_file:
        summary = json.load(in_file)
    for family_set in FAMILY_SETS:
        target = "family_" + family_set
        best = summary[family_set]["best_setting"]
        X_train, X_val, column_names = build_features(train, val, STAGES, int(best["min_count"]))

        # 4. Build the model with its best setting from CV
        if model_name == "logreg":
            class_weight = None
            if best["class_weight"] == "balanced":
                class_weight = "balanced"
            model = LogisticRegression(C=float(best["C"]), class_weight=class_weight, max_iter=3000,
                                       random_state=SEED)
        elif model_name == "knn":
            if best["metric"] == "jaccard":
                X_train = X_train.toarray().astype(bool)
                X_val = X_val.toarray().astype(bool)
            model = KNeighborsClassifier(n_neighbors=int(best["k"]), weights=best["weights"],
                                         metric=best["metric"], algorithm="brute", n_jobs=-1)
        else:
            # The text "(128, 64)" is turned back into the numbers 128 and 64
            hidden = []
            for size in best["hidden"].strip("(),").split(","):
                hidden.append(int(size))
            model = MLPClassifier(hidden_layer_sizes=tuple(hidden), alpha=float(best["alpha"]),
                                  early_stopping=True, max_iter=200, random_state=SEED)

        # 5. Train on all of train and predict val
        model.fit(X_train, train[target])
        pred = model.predict(X_val)
        rankings = val_ranking[family_set]

        # 6. Chance answers: the same answers, shuffled between perfumes (100 times)
        shuffles = []
        for repeat in range(100):
            shuffles.append(rng.permutation(pred))

        # 7. Score each top-k level for the model and for chance
        result = {"model": model_name, "family_set": family_set}
        for k in TOP_K:
            hits = []
            for answer, ranking in zip(pred, rankings):
                hits.append(answer in ranking[:k])
            chance_scores = []
            for shuffled in shuffles:
                chance_hits = []
                for answer, ranking in zip(shuffled, rankings):
                    chance_hits.append(answer in ranking[:k])
                chance_scores.append(np.mean(chance_hits))
            result["top" + str(k)] = round(float(np.mean(hits)), 4)
            result["top" + str(k) + "_chance"] = round(float(np.mean(chance_scores)), 4)
            result["top" + str(k) + "_gain"] = round(result["top" + str(k)] - result["top" + str(k) + "_chance"], 4)

        # 7a. The same top-k hit rates on TRAIN. A big gap to val means overfitting.
        # Error = 1 - hit rate.
        train_pred = model.predict(X_train)
        for k in TOP_K:
            hits = []
            for answer, ranking in zip(train_pred, train_ranking[family_set]):
                hits.append(answer in ranking[:k])
            result["train_top" + str(k)] = round(float(np.mean(hits)), 4)

        # 7b. Macro-F1 on train and val (every family counts the same)
        result["train_macro_f1"] = round(f1_score(train[target], train_pred, average="macro"), 4)
        result["val_macro_f1"] = round(f1_score(val[target], pred, average="macro"), 4)

        # 7c. Top-k macro-F1: an answer in the first k families counts as right.
        # So the "true" family becomes the answer when it is in the first k, else the first family.
        # For k = 1 this is the normal macro-F1.
        for k in TOP_K:
            lenient_val = []
            for answer, ranking in zip(pred, rankings):
                if answer in ranking[:k]:
                    lenient_val.append(answer)
                else:
                    lenient_val.append(ranking[0])
            lenient_train = []
            for answer, ranking in zip(train_pred, train_ranking[family_set]):
                if answer in ranking[:k]:
                    lenient_train.append(answer)
                else:
                    lenient_train.append(ranking[0])
            result["train_top" + str(k) + "_macro_f1"] = round(f1_score(lenient_train, train_pred, average="macro"), 4)
            result["val_top" + str(k) + "_macro_f1"] = round(f1_score(lenient_val, pred, average="macro"), 4)
            # 7d. Chance for top-k macro-F1: the same grading on the shuffled answers
            chance_scores = []
            for shuffled in shuffles:
                lenient_chance = []
                for answer, ranking in zip(shuffled, rankings):
                    if answer in ranking[:k]:
                        lenient_chance.append(answer)
                    else:
                        lenient_chance.append(ranking[0])
                chance_scores.append(f1_score(lenient_chance, shuffled, average="macro"))
            result["val_top" + str(k) + "_macro_f1_chance"] = round(float(np.mean(chance_scores)), 4)

        # 8. Of the wrong answers, how many are the second family? (near-misses)
        wrong = 0
        second = 0
        for answer, ranking in zip(pred, rankings):
            if answer != ranking[0]:
                wrong += 1
                if len(ranking) >= 2 and answer == ranking[1]:
                    second += 1
        result["wrong_answers"] = wrong
        result["wrong_that_are_second_family"] = round(second / wrong, 4)
        rows.append(result)

        # 9. The same check for each true family, so that we see where the near-misses are
        for family in sorted(set(val[target])):
            top1 = []
            top2 = []
            for answer, ranking in zip(pred, rankings):
                if ranking[0] == family:
                    top1.append(answer == ranking[0])
                    top2.append(answer in ranking[:2])
            per_family_rows.append({
                "model": model_name,
                "family_set": family_set,
                "true_family": family,
                "perfumes": len(top1),
                "top1": round(float(np.mean(top1)), 3),
                "top2": round(float(np.mean(top2)), 3),
            })
        print("done:", model_name, family_set, flush=True)

# 10. Print the results
results = pd.DataFrame(rows)
per_family = pd.DataFrame(per_family_rows)
for family_set in FAMILY_SETS:
    print("\n=== " + family_set + " families ===")
    part = results[results["family_set"] == family_set].drop(columns="family_set")
    print(part.to_string(index=False))
    print("\nError (1 - hit rate), train vs val:")
    for index, row in part.iterrows():
        line = row["model"]
        for k in TOP_K:
            line += "  top" + str(k) + ": train " + str(round(1 - row["train_top" + str(k)], 3))
            line += " val " + str(round(1 - row["top" + str(k)], 3))
        print(line)
    print("\nMacro-F1, train vs val:")
    print(part[["model", "train_macro_f1", "val_macro_f1"]].to_string(index=False))
    for k in [2, 3]:
        name = "top" + str(k) + "_macro_f1"
        print("\nTop-" + str(k) + " macro-F1 (an answer in the first " + str(k) + " families is right), train vs val vs chance:")
        print(part[["model", "train_" + name, "val_" + name, "val_" + name + "_chance"]].to_string(index=False))
    print("\nPer true family (top-1 vs top-2):")
    part = per_family[per_family["family_set"] == family_set]
    print(part.pivot(index="true_family", columns="model", values=["top1", "top2"]).to_string())

# 11. Save the results, so that the report can use them
os.makedirs("reports", exist_ok=True)
results.to_csv("reports/topk_results.csv", index=False)
per_family.to_csv("reports/topk_per_family.csv", index=False)

# 12. Chart: train vs val for each model, as score and as error (six families).
# kNN train is not a fair score: a train perfume is its own nearest neighbor.
os.makedirs("reports/figures", exist_ok=True)
six = results[results["family_set"] == "six"]
x = np.arange(len(six))
figure, axes = plt.subplots(1, 2, figsize=(11, 4))
for axis, score_or_error in zip(axes, ["score", "error"]):
    train_values = six["train_macro_f1"].to_numpy()
    val_values = six["val_macro_f1"].to_numpy()
    if score_or_error == "error":
        train_values = 1 - train_values
        val_values = 1 - val_values
    axis.bar(x - 0.2, train_values, width=0.4, label="train")
    axis.bar(x + 0.2, val_values, width=0.4, label="validation")
    for position, train_value, val_value in zip(x, train_values, val_values):
        axis.text(position - 0.2, train_value + 0.01, str(round(train_value, 2)), ha="center")
        axis.text(position + 0.2, val_value + 0.01, str(round(val_value, 2)), ha="center")
    axis.set_xticks(x)
    axis.set_xticklabels(["LogReg", "kNN (train not fair)", "MLP"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("macro-F1 " + score_or_error)
    axis.set_title("Train vs validation macro-F1 " + score_or_error + " (six families)")
    axis.legend()
figure.tight_layout()
figure.savefig("reports/figures/train_vs_val.png", dpi=120)
plt.close(figure)

# 13. Charts: train vs val for top-1, top-2 and top-3, one panel per model (six families).
# Top row = score, bottom row = error (1 - score). The black line is the chance score on val.
# One chart for macro-F1 and one for the hit rate (share of answers that count as right).
MODEL_TITLES = {"logreg": "LogReg", "knn": "kNN (train not fair)", "mlp": "MLP"}
for metric, file_name, label in [("macro_f1", "topk_macro_f1.png", "macro-F1"),
                                 ("hit", "topk_hit_rate.png", "hit rate")]:
    figure, axes = plt.subplots(2, len(MODELS), figsize=(5 * len(MODELS), 8))
    for column, model_name in enumerate(MODELS):
        row = six[six["model"] == model_name].iloc[0]
        train_scores = []
        val_scores = []
        chance_scores = []
        for k in TOP_K:
            if metric == "macro_f1":
                train_scores.append(row["train_top" + str(k) + "_macro_f1"])
                val_scores.append(row["val_top" + str(k) + "_macro_f1"])
                chance_scores.append(row["val_top" + str(k) + "_macro_f1_chance"])
            else:
                train_scores.append(row["train_top" + str(k)])
                val_scores.append(row["top" + str(k)])
                chance_scores.append(row["top" + str(k) + "_chance"])
        for line, score_or_error in enumerate(["score", "error"]):
            axis = axes[line, column]
            train_values = np.array(train_scores)
            val_values = np.array(val_scores)
            chance_values = np.array(chance_scores)
            if score_or_error == "error":
                train_values = 1 - train_values
                val_values = 1 - val_values
                chance_values = 1 - chance_values
            x = np.arange(len(TOP_K))
            axis.bar(x - 0.2, train_values, width=0.4, label="train")
            axis.bar(x + 0.2, val_values, width=0.4, label="validation")
            axis.hlines(chance_values, x + 0.0, x + 0.4, colors="black", label="chance (validation)")
            for position, train_value, val_value in zip(x, train_values, val_values):
                axis.text(position - 0.2, train_value + 0.01, str(round(train_value, 2)), ha="center")
                axis.text(position + 0.2, val_value + 0.01, str(round(val_value, 2)), ha="center")
            axis.set_xticks(x)
            axis.set_xticklabels(["top-1", "top-2", "top-3"])
            axis.set_ylim(0, 1.25)
            axis.set_ylabel(label + " " + score_or_error)
            axis.set_title(MODEL_TITLES[model_name] + ": " + label + " " + score_or_error)
            axis.legend(loc="upper center", ncol=3, fontsize=8)
    figure.tight_layout()
    figure.savefig("reports/figures/" + file_name, dpi=120)
    plt.close(figure)
