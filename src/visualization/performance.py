"""Charts that show how well the models do. Each chart is saved to reports/figures/."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data.family_map import FOUR_FAMILIES
from src.models.experiments import STAGE_SUBSETS


def plot_confusion_matrices(scores: dict, title: str, file_path: str) -> None:
    """One confusion matrix per model, side by side. Rows = true family, columns = predicted family."""
    figure, axes = plt.subplots(1, len(scores), figsize=(4.5 * len(scores), 4))
    for axis, model_name in zip(axes, scores):
        sns.heatmap(scores[model_name]["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=FOUR_FAMILIES, yticklabels=FOUR_FAMILIES, ax=axis)
        axis.set_title(model_name)
        axis.set_xlabel("Predicted family")
        axis.set_ylabel("True family")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(file_path, dpi=150)
    plt.close(figure)


def plot_model_comparison(scores: dict, title: str, file_path: str) -> None:
    """Bar chart: macro-F1 and accuracy for each model."""
    table = pd.DataFrame({
        "macro-F1": [scores[model_name]["macro_f1"] for model_name in scores],
        "accuracy": [scores[model_name]["accuracy"] for model_name in scores],
    }, index=list(scores))
    axis = table.plot(kind="bar", figsize=(7, 4), rot=0)
    axis.set_ylim(0, 1)
    axis.set_title(title)
    axis.set_xlabel("Model")
    axis.set_ylabel("Score")
    plt.tight_layout()
    plt.savefig(file_path, dpi=150)
    plt.close()


def plot_recall_per_family(scores: dict, file_path: str) -> None:
    """Bar chart: recall per family for each model. Low recall = the model misses that family."""
    table = pd.DataFrame(index=FOUR_FAMILIES)
    for model_name in scores:
        recalls = []
        for family in FOUR_FAMILIES:
            recalls.append(scores[model_name]["per_family"][family]["recall"])
        table[model_name] = recalls
    axis = table.plot(kind="bar", figsize=(8, 4), rot=0)
    axis.set_ylim(0, 1)
    axis.set_title("Recall per family on val: does each model find the small families?")
    axis.set_xlabel("Family")
    axis.set_ylabel("Recall (share of real perfumes found)")
    plt.tight_layout()
    plt.savefig(file_path, dpi=150)
    plt.close()


def plot_stage_results(stage_table: pd.DataFrame, file_path: str) -> None:
    """Bar chart: CV macro-F1 for each note stage subset, one bar color per model."""
    table = stage_table.pivot(index="subset", columns="model", values="cv_macro_f1")
    table = table.loc[list(STAGE_SUBSETS)]
    axis = table.plot(kind="bar", figsize=(9, 5), rot=0)
    axis.set_title("Macro-F1 for each note stage subset")
    axis.set_xlabel("Note stages used as features")
    axis.set_ylabel("CV macro-F1 (mean of 5 folds)")
    plt.tight_layout()
    plt.savefig(file_path, dpi=150)
    plt.close()


def plot_learning_curve(curve_table: pd.DataFrame, model_name: str, file_path: str) -> None:
    """Line chart: train and validation macro-F1 as the number of training perfumes grows."""
    part = curve_table[curve_table["model"] == model_name]
    plt.figure(figsize=(6, 4))
    plt.plot(part["train_rows"], part["train_macro_f1"], marker="o", label="train")
    plt.plot(part["train_rows"], part["validation_macro_f1"], marker="o", label="validation (CV)")
    plt.title("Learning curve: " + model_name)
    plt.xlabel("Number of training perfumes")
    plt.ylabel("Macro-F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(file_path, dpi=150)
    plt.close()
