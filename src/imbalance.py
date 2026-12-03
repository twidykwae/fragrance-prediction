"""Class imbalance: does each model find the small families? Run from the project root:
python -m src.imbalance   (run src.logreg, src.knn and src.mlp first)

This script trains nothing. It reads the val results of the three models.
Recall = the share of the real perfumes of a family that the model finds.
A model that ignores a small family has a low recall for it.
Only LogReg uses balanced class weights. kNN and the MLP do not.
The test set is not used here.
"""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAMILY_SET = "four"
MODELS = ["logreg", "knn", "mlp"]
MODEL_NAMES = {"logreg": "LogReg (balanced weights)", "knn": "kNN (no weights)", "mlp": "MLP (no weights)"}

# 1. Read precision, recall and F1 for each family from the val results
rows = []
for model in MODELS:
    with open("reports/" + model + "_val_" + FAMILY_SET + ".json", encoding="utf-8") as in_file:
        results = json.load(in_file)
    for family, scores in results["per_family"].items():
        # The report also has summary rows ("accuracy", "macro avg"). We skip them.
        if family in ["accuracy", "macro avg", "weighted avg"]:
            continue
        rows.append({
            "model": model,
            "family": family,
            "val_perfumes": int(scores["support"]),
            "precision": scores["precision"],
            "recall": scores["recall"],
            "f1": scores["f1-score"],
        })
table = pd.DataFrame(rows)

# 2. Sort the families from the biggest to the smallest, so the chart reads left to right
sizes = table[table["model"] == "logreg"].set_index("family")["val_perfumes"]
sizes = sizes.sort_values(ascending=False)
families = list(sizes.index)
shares = sizes / sizes.sum()

# 3. Print the table and save it for the report
table["family_share"] = table["family"].map(shares)
print(table.round(3).to_string(index=False))
table.to_csv("reports/imbalance_" + FAMILY_SET + ".csv", index=False)

# 4. Chart: recall for each family and model. Small families are on the right.
figure, axis = plt.subplots(figsize=(9, 5))
bar_width = 0.27
positions = np.arange(len(families))
for model_number, model in enumerate(MODELS):
    part = table[table["model"] == model].set_index("family").loc[families]
    bars = axis.bar(positions + (model_number - 1) * bar_width, part["recall"], bar_width, label=MODEL_NAMES[model])
    # Write the recall on each bar, so the small values are easy to read
    for bar, recall in zip(bars, part["recall"]):
        axis.text(bar.get_x() + bar.get_width() / 2, recall + 0.01, f"{recall:.2f}", ha="center", fontsize=8)
labels = []
for family in families:
    labels.append(family + "\n(" + f"{shares[family]:.0%}" + " of val)")
axis.set_xticks(positions)
axis.set_xticklabels(labels)
axis.set_ylim(0, 1)
axis.set_title("Recall per family: does each model find the small families? (val, four families)")
axis.set_xlabel("family (biggest on the left, smallest on the right)")
axis.set_ylabel("recall (share of real perfumes found)")
axis.legend()
figure.tight_layout()
figure.savefig("reports/figures/imbalance_recall_" + FAMILY_SET + ".png", dpi=120)
plt.close(figure)
