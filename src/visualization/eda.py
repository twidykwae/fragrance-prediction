"""Charts that describe the data. Each chart is saved to reports/figures/."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.features.build_features import STAGES, split_notes


def plot_family_counts(df: pd.DataFrame, file_path: str) -> None:
    """Bar chart: how many perfumes each family has."""
    counts = df["family_four"].value_counts()
    plt.figure(figsize=(6, 4))
    plt.bar(counts.index, counts.values)
    plt.title("Perfumes per family (pure data)")
    plt.xlabel("Family")
    plt.ylabel("Number of perfumes")
    plt.tight_layout()
    plt.savefig(file_path, dpi=150)
    plt.close()


def plot_cleaning_steps(pure_log: dict, file_path: str) -> None:
    """Bar chart: how many perfumes each pure-filter step removed."""
    steps = []
    removed = []
    for key in pure_log:
        if key.startswith("dropped_"):
            steps.append(key.replace("dropped_", "").replace("_", " "))
            removed.append(pure_log[key])
    plt.figure(figsize=(8, 4))
    plt.barh(steps, removed)
    plt.title("Perfumes removed by each pure-filter step")
    plt.xlabel("Number of perfumes removed")
    plt.ylabel("Step")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(file_path, dpi=150)
    plt.close()


def plot_top_notes(df: pd.DataFrame, file_path: str, top_n: int = 15) -> None:
    """Bar chart: the most common notes over all three stages."""
    counts = {}
    for stage in STAGES:
        for notes in df[stage + "_notes"]:
            for note in split_notes(notes):
                counts[note] = counts.get(note, 0) + 1
    counts = pd.Series(counts).sort_values(ascending=False).head(top_n)
    plt.figure(figsize=(7, 5))
    plt.barh(counts.index, counts.values)
    plt.title("The " + str(top_n) + " most common notes (pure data)")
    plt.xlabel("Number of times the note is listed")
    plt.ylabel("Note")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(file_path, dpi=150)
    plt.close()
