"""Research question 2 (note stages) and question 3 (learning curves).

Each model keeps its best setting from tuning. It is not tuned again. The test set is not used.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score, learning_curve

from src.features.build_features import stage_notes
from src.models.train_model import SEED, TARGET, make_folds

STAGE_SUBSETS = {
    "top": ["top"],
    "mid": ["mid"],
    "base": ["base"],
    "top+mid": ["top", "mid"],
    "top+base": ["top", "base"],
    "mid+base": ["mid", "base"],
    "all": ["top", "mid", "base"],
}
TRAIN_SHARES = [0.1, 0.25, 0.5, 0.75, 1.0]


def run_stage_experiment(best_pipelines: dict, train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Score every model on every note stage subset: 5-fold CV inside train, then one val score."""
    folds = make_folds(train)
    rows = []
    for subset_name in STAGE_SUBSETS:
        train_notes = stage_notes(train, STAGE_SUBSETS[subset_name])
        val_notes = stage_notes(val, STAGE_SUBSETS[subset_name])
        for model_name in best_pipelines:
            # clone gives an untrained copy with the same settings
            pipeline = clone(best_pipelines[model_name])
            cv_scores = cross_val_score(pipeline, train_notes, train[TARGET], cv=folds, scoring="f1_macro", n_jobs=-1)
            pipeline.fit(train_notes, train[TARGET])
            val_f1 = f1_score(val[TARGET], pipeline.predict(val_notes), average="macro")
            rows.append({
                "subset": subset_name,
                "model": model_name,
                "cv_macro_f1": round(cv_scores.mean(), 4),
                "cv_std": round(cv_scores.std(), 4),
                "val_macro_f1": round(val_f1, 4),
            })
    return pd.DataFrame(rows)


def run_learning_curves(best_pipelines: dict, train: pd.DataFrame) -> pd.DataFrame:
    """Train each model on a growing share of train (10% ... 100%) and score it with 5-fold CV."""
    folds = make_folds(train)
    rows = []
    for model_name in best_pipelines:
        # shuffle=True takes a random share of rows, not the first rows of the file
        sizes, train_scores, held_scores = learning_curve(
            clone(best_pipelines[model_name]), train["notes"], train[TARGET], cv=folds,
            train_sizes=TRAIN_SHARES, scoring="f1_macro", shuffle=True, random_state=SEED, n_jobs=-1)
        for i in range(len(sizes)):
            rows.append({
                "model": model_name,
                "train_rows": int(sizes[i]),
                "train_macro_f1": round(np.mean(train_scores[i]), 4),
                "validation_macro_f1": round(np.mean(held_scores[i]), 4),
            })
    return pd.DataFrame(rows)
