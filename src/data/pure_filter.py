"""Keep only the "pure" perfumes: perfumes with one clear family.

A perfume is pure when its first two accords (that have a family) are in the same
of the four families. Example: "Citrus, Fresh, Woody" is pure fresh.
"Woody, Floral" is a blend and is removed.
The pure flag and the rating count only choose rows. They are never features.
"""

import os

import pandas as pd

from src.data.family_map import SIX_TO_FOUR
from src.data.load_data import load_fragrantica_data, load_processed_data
from src.features.build_features import split_notes
from src.utils.helper_functions import save_json

# Accords come from community votes. Few ratings = few votes = less reliable accords.
MIN_RATINGS = 10
# Very short note lists give the model too little to go on
MIN_NOTES = 4


def add_fragrantica(clean: pd.DataFrame, fragrantica: pd.DataFrame) -> pd.DataFrame:
    """Put the pure Fragrantica perfumes under the clean Parfumo perfumes, then flag label conflicts again."""
    # 1. Mark where each row comes from. Source is metadata, never a feature.
    clean = clean.copy()
    clean["source"] = "parfumo"
    fragrantica = fragrantica.copy()
    fragrantica["source"] = "fragrantica"
    combined = pd.concat([clean, fragrantica], ignore_index=True)
    # 2. Fragrantica pure values were read as text, so make them True / False again
    combined["pure"] = combined["pure"].astype(str) == "True"
    # 3. Identical notes with different families can now come from two sources, so check all rows again
    notes = combined["top_notes"] + " # " + combined["mid_notes"] + " # " + combined["base_notes"]
    families_per_notes = combined.groupby(notes)["family"].nunique()
    conflict_notes = families_per_notes[families_per_notes > 1].index
    combined["label_conflict"] = notes.isin(conflict_notes).astype(int)
    return combined


def keep_pure_perfumes(clean: pd.DataFrame) -> tuple:
    """Return the pure perfumes and a log of how many rows each step removed."""
    log = {"start_rows": len(clean)}
    df = clean

    # 1. Keep pure perfumes (no blends)
    log["dropped_blends"] = int((~df["pure"]).sum())
    df = df[df["pure"]]

    # 2. Keep perfumes with enough ratings
    log["dropped_few_ratings"] = int((df["rating_count"] < MIN_RATINGS).sum())
    df = df[df["rating_count"] >= MIN_RATINGS]

    # 3. Keep perfumes with notes in all three stages
    has_all_stages = (df["top_notes"] != "") & (df["mid_notes"] != "") & (df["base_notes"] != "")
    log["dropped_missing_stage"] = int((~has_all_stages).sum())
    df = df[has_all_stages]

    # 4. Keep perfumes with at least MIN_NOTES notes
    note_count = []
    for top, mid, base in zip(df["top_notes"], df["mid_notes"], df["base_notes"]):
        note_count.append(len(split_notes(top)) + len(split_notes(mid)) + len(split_notes(base)))
    note_count = pd.Series(note_count, index=df.index)
    log["dropped_few_notes"] = int((note_count < MIN_NOTES).sum())
    df = df[note_count >= MIN_NOTES]

    # 5. Remove rows whose exact notes also appear with another family (in ALL clean perfumes)
    log["dropped_label_conflicts"] = int((df["label_conflict"] == 1).sum())
    df = df[df["label_conflict"] == 0].copy()

    # 6. Remove a perfume if its versions do not agree on the family
    df["family_four"] = df["family"].map(SIX_TO_FOUR)
    perfume = df["name"].str.lower().str.strip() + " | " + df["brand"].str.lower().str.strip()
    families_per_perfume = df.groupby(perfume)["family_four"].transform("nunique")
    log["dropped_perfume_family_conflicts"] = int((families_per_perfume > 1).sum())
    df = df[families_per_perfume == 1]
    perfume = perfume[families_per_perfume == 1]

    # 7. Keep one row per perfume, so no perfume counts twice
    log["dropped_extra_versions"] = int(perfume.duplicated().sum())
    df = df[~perfume.duplicated()]
    perfume = perfume[~perfume.duplicated()]

    # 8. Keep one row per note set (a flanker with the same notes is a copy)
    note_set = df["top_notes"] + " # " + df["mid_notes"] + " # " + df["base_notes"]
    log["dropped_same_notes"] = int(note_set.duplicated().sum())
    df = df[~note_set.duplicated()].copy()
    perfume = perfume[~note_set.duplicated()]

    # 9. Each row is now its own perfume. The CV folds need a group column, so we give it the perfume.
    df["group"] = perfume.values
    log["pure_rows"] = len(df)
    log["family_counts"] = df["family_four"].value_counts().to_dict()
    if "source" in df.columns:
        log["source_counts"] = df["source"].value_counts().to_dict()
    return df, log


if __name__ == "__main__":
    clean = load_processed_data("data/processed/perfumes_clean.csv")
    fragrantica = load_fragrantica_data("data/external/fragrantica_pure.csv")
    combined = add_fragrantica(clean, fragrantica)
    pure, log = keep_pure_perfumes(combined)
    os.makedirs("data/processed", exist_ok=True)
    pure.to_csv("data/processed/perfumes_pure.csv", index=False)
    save_json(log, "data/processed/pure_log.json")
    print(log)
