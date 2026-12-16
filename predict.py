"""Ask the models for the family of a perfume: python predict.py

Run main.py first. It saves the best setting of each model in reports/<model>_val_pure.json.
This script trains LogReg, kNN and the MLP with those settings on train (about 10 seconds).
Then it shows one example perfume per family from val, and asks you to type in your own notes.
"""

import json

import pandas as pd

from src.features.build_features import STAGES, stage_notes
from src.models.knn_model import build_knn_model
from src.models.logreg_model import build_logreg_model
from src.models.mlp_model import build_mlp_model
from src.models.train_model import TARGET, make_pipeline

SEED = 42
MODELS = {"logreg": build_logreg_model, "knn": build_knn_model, "mlp": build_mlp_model}
STAGE_NAMES = {"top": "top:   ", "mid": "middle:", "base": "base:  "}


def train_best_models(train: pd.DataFrame) -> dict:
    """Train each model on all of train with the best setting found in CV."""
    trained = {}
    for model_name in MODELS:
        # 1. Read the best setting that main.py saved
        with open("reports/" + model_name + "_val_pure.json") as in_file:
            best_params = json.load(in_file)["best_params"]
        # 2. Build the pipeline (notes -> 0/1 columns -> model) and apply that setting
        model, param_grid = MODELS[model_name]()
        pipeline = make_pipeline(model)
        pipeline.set_params(**best_params)
        # 3. Train on all of train
        pipeline.fit(train["notes"], train[TARGET])
        trained[model_name] = pipeline
    return trained


def show_predictions(trained: dict, perfume: pd.DataFrame) -> None:
    """Print the notes of one perfume, its true family (if known) and each model's guess."""
    print("\n" + str(perfume["name"].iloc[0]))
    for stage in STAGES:
        print("  " + STAGE_NAMES[stage], perfume[stage + "_notes"].iloc[0])
    if TARGET in perfume.columns:
        print("  TRUE FAMILY:", perfume[TARGET].iloc[0])
    for model_name in trained:
        guess = trained[model_name].predict(perfume["notes"])[0]
        print("  " + model_name.ljust(7), "predicts", guess)


def clean_typed_notes(text: str) -> str:
    """Turn typed text like " Bergamot,lemon " into "bergamot, lemon" (the format of the data)."""
    notes = []
    for note in text.split(","):
        # The data has lowercase note names without extra spaces
        note = note.strip().lower()
        if note != "":
            notes.append(note)
    return ", ".join(notes)


def find_unknown_notes(perfume: pd.DataFrame, known_notes: dict) -> list:
    """Return the typed notes that no train perfume has. The models cannot use them."""
    unknown = []
    for stage_note in perfume["notes"].iloc[0].split(", "):
        if stage_note != "" and stage_note not in known_notes:
            unknown.append(stage_note)
    return unknown


def ask_for_perfume() -> pd.DataFrame:
    """Ask for the top, middle and base notes. Return None if the user types nothing."""
    print("\nType the notes, separated by commas (for example: bergamot, lemon).")
    top = clean_typed_notes(input("  top notes:    "))
    mid = clean_typed_notes(input("  middle notes: "))
    base = clean_typed_notes(input("  base notes:   "))
    if top == "" and mid == "" and base == "":
        return None
    perfume = pd.DataFrame([{"name": "Your perfume", "top_notes": top, "mid_notes": mid, "base_notes": base}])
    perfume["notes"] = stage_notes(perfume, STAGES)
    return perfume


def main() -> None:
    # 1. Load the data that main.py made
    train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
    val = pd.read_csv("data/processed/val.csv", keep_default_na=False)
    train["notes"] = stage_notes(train, STAGES)
    val["notes"] = stage_notes(val, STAGES)

    # 2. Train the three models
    print("Training the three models (about 10 seconds)...")
    trained = train_best_models(train)

    # 3. One val perfume per family. Val, not test, because the test set is used only once.
    examples = val.groupby(TARGET).sample(n=1, random_state=SEED)
    for row_number in range(len(examples)):
        show_predictions(trained, examples.iloc[[row_number]])

    # 4. Your own perfumes. Press Enter three times to stop.
    known_notes = trained["logreg"].named_steps["notes"].vocabulary_
    print("\n--- Now try your own perfume. Press Enter three times to stop. ---")
    perfume = ask_for_perfume()
    while perfume is not None:
        unknown = find_unknown_notes(perfume, known_notes)
        if len(unknown) > 0:
            # A typo or a rare note gets no column, so the models skip it
            print("  Not in the training data (the models ignore these):", ", ".join(unknown))
        show_predictions(trained, perfume)
        perfume = ask_for_perfume()
    print("Done.")


if __name__ == "__main__":
    main()
