"""Clean the raw Parfumo data and make the target (the family).

Duplicate rules:
A. Remove rows that are the same in every column.
B. One perfume in many concentrations, with the same notes and the same family,
   becomes one row. Its concentrations are kept as a list in "concentration".
C. Versions of one perfume with different notes stay as separate rows.
D. Identical notes with different families are kept here and flagged (label_conflict = 1).
   src/data/pure_filter.py removes them.
"""

import os

import pandas as pd

from src.data.family_map import ACCORD_TO_FAMILY, SIX_TO_FOUR
from src.data.load_data import load_raw_data
from src.utils.helper_functions import save_json

# Different spellings of the same note. The left name becomes the right name.
# We only merge exact names. We never merge by substring, because
# "rose" is inside "rosemary", "rosewood" and "tuberose".
NOTE_VARIANTS = {
    "cedar": "cedarwood",
    "waterlily": "water lily",
    "sourmilk": "sour milk",
    "ambrox": "ambroxan",
}


def normalize_note(note: str) -> str:
    """Clean one note name, so that one note has only one spelling."""
    note = note.lower()
    note = note.replace("®", "")
    note = note.replace("™", "")
    # Remove extra spaces inside the name and at the ends
    note = " ".join(note.split())
    if note in NOTE_VARIANTS:
        note = NOTE_VARIANTS[note]
    return note


def normalize_note_list(notes) -> str:
    """Clean a full cell such as "Bergamot, Lemon". Return "bergamot, lemon"."""
    # A missing cell becomes an empty text
    if not isinstance(notes, str):
        return ""
    cleaned = []
    for note in notes.split(","):
        note = normalize_note(note)
        # Two spellings can become the same note. Keep it one time only.
        if note != "" and note not in cleaned:
            cleaned.append(note)
    return ", ".join(cleaned)


def accord_families(main_accords) -> list:
    """Return the six-family of each accord that has one, in accord order."""
    if not isinstance(main_accords, str):
        return []
    families = []
    for accord in main_accords.split(","):
        accord = accord.strip()
        if accord in ACCORD_TO_FAMILY:
            families.append(ACCORD_TO_FAMILY[accord])
    return families


def derive_family(main_accords):
    """Return the family of the first accord that has one. Return None if none has."""
    # Parfumo sorts the accords by strength, so the first one is the main character
    families = accord_families(main_accords)
    if len(families) == 0:
        return None
    return families[0]


def is_pure(main_accords) -> bool:
    """Return True if the first two accords with a family are in the same of the four families."""
    families = accord_families(main_accords)
    # One accord alone is not enough proof, so we need two
    if len(families) < 2:
        return False
    return SIX_TO_FOUR[families[0]] == SIX_TO_FOUR[families[1]]


def find_base_names(df: pd.DataFrame) -> list:
    """Return the real perfume names, without the brand, year and concentration at the end."""
    base_names = []
    raw_names = df["Name"].fillna("")
    for number, name, brand, year, concentration in zip(df["Number"], raw_names, df["Brand"], df["Release_Year"], df["Concentration"]):
        name = name.strip()
        # 1. When a concentration is given, the scraper adds " <brand> <year> <concentration>".
        # Example: "Glicine Acca Kappa 2004 Eau de Parfum" is "Glicine".
        if isinstance(concentration, str):
            for part in [concentration, year, brand]:
                if isinstance(part, str) and name.endswith(" " + part):
                    name = name[: -len(part) - 1].strip()
        # 2. The scraper moved a number at the start of the name into "Number". We put it back.
        if isinstance(number, str):
            name = number + " " + name
        base_names.append(name)
    return base_names


def clean_dataset(raw: pd.DataFrame) -> tuple:
    """Clean the raw data. Return the clean table and a log of how many rows each step removed."""
    log = {"raw_rows": len(raw)}

    # 1. Remove the repeated header rows (the scraper wrote the header as data)
    is_header = (raw["Name"] == "Name") & (raw["Brand"] == "Brand")
    df = raw[~is_header]
    log["dropped_header_rows"] = int(is_header.sum())

    # 2. Rule A: remove rows that are the same in every column
    rows_before = len(df)
    df = df.drop_duplicates()
    log["dropped_exact_duplicates"] = rows_before - len(df)

    # 3. Remove duplicate URLs. One brand was scraped two times. We keep the first copy.
    rows_before = len(df)
    df = df.drop_duplicates("URL")
    log["dropped_duplicate_urls"] = rows_before - len(df)

    # 4. Start the clean table. Main_Accords is not copied, so it cannot become a feature.
    clean = pd.DataFrame()
    clean["name"] = find_base_names(df)
    clean["brand"] = df["Brand"].values
    clean["concentration"] = df["Concentration"].fillna("").values
    clean["url"] = df["URL"].values
    clean["top_notes"] = df["Top_Notes"].apply(normalize_note_list).values
    clean["mid_notes"] = df["Middle_Notes"].apply(normalize_note_list).values
    clean["base_notes"] = df["Base_Notes"].apply(normalize_note_list).values

    # 5. The target and two metadata columns. They are never features.
    # pure and rating_count are only used to choose rows (src/data/pure_filter.py).
    clean["family"] = df["Main_Accords"].apply(derive_family).values
    clean["pure"] = df["Main_Accords"].apply(is_pure).values
    ratings = pd.to_numeric(df["Rating_Count"], errors="coerce")
    clean["rating_count"] = ratings.fillna(0).astype(int).values

    # 6. Remove perfumes with no notes in all three stages (they have no features)
    has_notes = (clean["top_notes"] != "") | (clean["mid_notes"] != "") | (clean["base_notes"] != "")
    log["dropped_no_notes"] = int((~has_notes).sum())
    clean = clean[has_notes]

    # 7. Remove perfumes with no family (they have no target)
    has_family = clean["family"].notna()
    log["dropped_no_family"] = int((~has_family).sum())
    clean = clean[has_family]

    # 8. Rule B: merge versions of one perfume with the same notes and the same family
    perfume = clean["name"].str.lower() + " | " + clean["brand"].str.lower().str.strip()
    notes = clean["top_notes"] + " # " + clean["mid_notes"] + " # " + clean["base_notes"]
    row_key = perfume + " | " + notes + " | " + clean["family"]
    concentrations = {}
    for key, concentration in zip(row_key, clean["concentration"]):
        if key not in concentrations:
            concentrations[key] = []
        if concentration != "" and concentration not in concentrations[key]:
            concentrations[key].append(concentration)
    is_repeat = row_key.duplicated()
    log["merged_same_notes_same_family"] = int(is_repeat.sum())
    clean = clean[~is_repeat].copy()
    joined = []
    for key in row_key[~is_repeat]:
        joined.append("; ".join(concentrations[key]))
    clean["concentration"] = joined

    # 9. Rule D: flag identical notes that have more than one family
    notes = clean["top_notes"] + " # " + clean["mid_notes"] + " # " + clean["base_notes"]
    families_per_notes = clean.groupby(notes)["family"].nunique()
    conflict_notes = families_per_notes[families_per_notes > 1].index
    clean["label_conflict"] = notes.isin(conflict_notes).astype(int)
    log["label_conflict_rows"] = int(clean["label_conflict"].sum())

    log["clean_rows"] = len(clean)
    log["family_counts"] = clean["family"].value_counts().to_dict()
    return clean, log


if __name__ == "__main__":
    raw = load_raw_data("data/raw/parfumo_data_clean.csv")
    clean, log = clean_dataset(raw)
    os.makedirs("data/processed", exist_ok=True)
    clean.to_csv("data/processed/perfumes_clean.csv", index=False)
    save_json(log, "data/processed/cleaning_log.json")
    print(log)
