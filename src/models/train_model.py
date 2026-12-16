"""Helpers to tune, train and score the models."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.data.family_map import FOUR_FAMILIES
from src.features.build_features import make_note_counter

SEED = 42
TARGET = "family_four"


def make_folds(train: pd.DataFrame, seed: int = SEED) -> list:
    """Split train into 5 folds for cross-validation. Return a list of (fit_rows, held_rows).

    Each fold keeps the family shares (stratified). The group column keeps one perfume
    in one fold. Every model uses the same seed, so all models get the same 5 folds.
    """
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = []
    for fit_rows, held_rows in splitter.split(train, train["family"], train["group"]):
        folds.append((fit_rows, held_rows))
    return folds


def make_pipeline(model) -> Pipeline:
    """Chain the two steps: notes -> 0/1 columns -> model.

    The note list is learned again on each fit, so a held-out fold stays unseen.
    We do not scale: every feature is already 0 or 1.
    """
    return Pipeline([("notes", make_note_counter(1)), ("model", model)])


def tune_model(model, param_grid: dict, train: pd.DataFrame) -> GridSearchCV:
    """Try every setting with 5-fold CV inside train. The best setting is then trained on all of train."""
    search = GridSearchCV(make_pipeline(model), param_grid, cv=make_folds(train), scoring="f1_macro", n_jobs=-1)
    search.fit(train["notes"], train[TARGET])
    return search


def score_predictions(true_families, predicted_families) -> dict:
    """Print and return the scores: macro-F1, accuracy, the per-family table and the confusion matrix."""
    scores = {
        "macro_f1": round(f1_score(true_families, predicted_families, average="macro"), 4),
        "accuracy": round(accuracy_score(true_families, predicted_families), 4),
    }
    print(scores)
    # Per-family results, so that small families are visible
    print(classification_report(true_families, predicted_families, labels=FOUR_FAMILIES, digits=3))
    scores["per_family"] = classification_report(true_families, predicted_families, labels=FOUR_FAMILIES, output_dict=True)
    scores["confusion_matrix"] = confusion_matrix(true_families, predicted_families, labels=FOUR_FAMILIES).tolist()
    return scores


def chance_scores(true_families, predicted_families) -> dict:
    """Score the same answers shuffled between perfumes. This keeps how often each family is said."""
    random_generator = np.random.default_rng(SEED)
    shuffled = random_generator.permutation(predicted_families)
    return {
        "macro_f1_chance": round(f1_score(true_families, shuffled, average="macro"), 4),
        "accuracy_chance": round(accuracy_score(true_families, shuffled), 4),
    }
