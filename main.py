"""Run the whole project from start to end: python main.py

Steps: clean the data, keep the pure perfumes, split, make EDA charts, tune four models
with 5-fold CV, compare them on val, run the note-stage and dataset-size experiments,
and score the models one time on the test set.
Every setting is chosen before the test step. Do not change a model after you see the test scores.
"""

import os

import pandas as pd

from src.data.load_data import load_fragrantica_data, load_raw_data
from src.data.preprocess import clean_dataset
from src.data.pure_filter import add_fragrantica, keep_pure_perfumes
from src.data.split_data import split_dataset
from src.features.build_features import STAGES, stage_notes
from src.models.experiments import run_learning_curves, run_stage_experiment
from src.models.knn_model import build_knn_model
from src.models.logreg_model import build_logreg_model
from src.models.mlp_model import build_mlp_model
from src.models.svm_model import build_svm_model
from src.models.train_model import TARGET, chance_scores, score_predictions, tune_model
from src.utils.helper_functions import save_json
from src.visualization.eda import plot_cleaning_steps, plot_family_counts, plot_top_notes
from src.visualization.performance import (
    plot_confusion_matrices,
    plot_learning_curve,
    plot_model_comparison,
    plot_recall_per_family,
    plot_stage_results,
)

SEED = 42
MODELS = {
    "logreg": build_logreg_model,
    "knn": build_knn_model,
    "mlp": build_mlp_model,
    "svm": build_svm_model,
}


def main() -> None:
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)

    print("---1. Loading data...")
    raw = load_raw_data("data/raw/parfumo_data_clean.csv")
    print("Raw rows:", len(raw))

    print("---2. Cleaning data...")
    clean, cleaning_log = clean_dataset(raw)
    clean.to_csv("data/processed/perfumes_clean.csv", index=False)
    save_json(cleaning_log, "data/processed/cleaning_log.json")
    print("Clean rows:", len(clean))

    print("---3. Adding the Fragrantica perfumes and keeping the pure perfumes...")
    # Made outside this project from the Kaggle Fragrantica file (see README). Only pure perfumes
    # that Parfumo does not have, so a Parfumo blend can never come back in.
    fragrantica = load_fragrantica_data("data/external/fragrantica_pure.csv")
    combined = add_fragrantica(clean, fragrantica)
    pure, pure_log = keep_pure_perfumes(combined)
    pure.to_csv("data/processed/perfumes_pure.csv", index=False)
    save_json(pure_log, "data/processed/pure_log.json")
    print("Pure rows:", len(pure), pure_log["family_counts"])

    print("---4. Splitting data 70 / 15 / 15...")
    train, val, test = split_dataset(pure, SEED)
    train.to_csv("data/processed/train.csv", index=False)
    val.to_csv("data/processed/val.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    print("train", len(train), "| val", len(val), "| test", len(test))

    print("---5. Creating EDA charts...")
    plot_family_counts(pure, "reports/figures/eda_family_counts.png")
    plot_cleaning_steps(pure_log, "reports/figures/eda_cleaning_steps.png")
    plot_top_notes(pure, "reports/figures/eda_top_notes.png")

    # The models read all notes as one list per perfume ("top_bergamot, mid_rose, ...")
    for part in [train, val, test]:
        part["notes"] = stage_notes(part, STAGES)

    print("---6. Tuning the models with 5-fold CV inside train (question 1)...")
    searches = {}
    val_scores = {}
    for model_name in MODELS:
        model, param_grid = MODELS[model_name]()
        search = tune_model(model, param_grid, train)
        searches[model_name] = search
        print("\n" + model_name, "best setting:", search.best_params_, "| CV macro-F1:", round(search.best_score_, 4))
        print("Val:")
        scores = score_predictions(val[TARGET], search.predict(val["notes"]))
        scores["best_params"] = search.best_params_
        scores["cv_macro_f1"] = round(search.best_score_, 4)
        val_scores[model_name] = scores
        save_json(scores, "reports/" + model_name + "_val_pure.json")

    print("---7. Comparing the models on val...")
    plot_model_comparison(val_scores, "Model comparison on val", "reports/figures/val_model_comparison.png")
    plot_confusion_matrices(val_scores, "Confusion matrices on val", "reports/figures/val_confusion_matrices.png")
    plot_recall_per_family(val_scores, "reports/figures/val_recall_per_family.png")

    # Each model with its best setting
    best_pipelines = {}
    for model_name in searches:
        best_pipelines[model_name] = searches[model_name].best_estimator_

    print("---8. Question 2: which note stage predicts the family best?")
    stage_table = run_stage_experiment(best_pipelines, train, val)
    stage_table.to_csv("reports/stages_pure.csv", index=False)
    plot_stage_results(stage_table, "reports/figures/stages_pure.png")
    print(stage_table.to_string(index=False))

    print("---9. Question 3: does more training data help?")
    curve_table = run_learning_curves(best_pipelines, train)
    curve_table.to_csv("reports/learning_curves_pure.csv", index=False)
    for model_name in best_pipelines:
        plot_learning_curve(curve_table, model_name, "reports/figures/learning_" + model_name + "_pure.png")
    print(curve_table.to_string(index=False))

    print("---10. Final test: each model scored one time on the test set...")
    test_scores = {}
    summary = []
    for model_name in searches:
        print("\n" + model_name, "test:")
        predictions = searches[model_name].predict(test["notes"])
        scores = score_predictions(test[TARGET], predictions)
        scores.update(chance_scores(test[TARGET], predictions))
        test_scores[model_name] = scores
        summary.append({
            "model": model_name,
            "val_macro_f1": val_scores[model_name]["macro_f1"],
            "test_macro_f1": scores["macro_f1"],
            "test_accuracy": scores["accuracy"],
            "test_macro_f1_chance": scores["macro_f1_chance"],
            "test_accuracy_chance": scores["accuracy_chance"],
        })
    summary = pd.DataFrame(summary)
    summary.to_csv("reports/final_test_pure.csv", index=False)
    save_json(test_scores, "reports/final_test_pure.json")
    plot_confusion_matrices(test_scores, "Confusion matrices on test", "reports/figures/test_confusion_matrices.png")
    plot_model_comparison(test_scores, "Model comparison on test", "reports/figures/test_model_comparison.png")
    print(summary.to_string(index=False))

    print("Done.")


if __name__ == "__main__":
    main()
