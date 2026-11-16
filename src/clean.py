"""Clean the raw Parfumo file and save it to data/processed/.

Run from the project root:  python -m src.clean

Steps:
1. Drop the repeated header rows and the duplicate URLs.
2. Derive the family from Main_Accords (see family_map.py).
3. Normalize the note names.
4. Drop rows that have no notes or no family.
5. Save the result. Main_Accords is NOT saved, so it cannot become a feature.
"""

import json
import re
from pathlib import Path

import pandas as pd

from src.family_map import derive_family

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "parfumo_data_clean.csv"
OUT_DIR = ROOT / "data" / "processed"
OUT_PATH = OUT_DIR / "perfumes_clean.csv"
LOG_PATH = OUT_DIR / "cleaning_log.json"

# Raw column -> name of the cleaned column.
NOTE_COLUMNS = {
    "Top_Notes": "top_notes",
    "Middle_Notes": "mid_notes",
    "Base_Notes": "base_notes",
}

# Different spellings of the same note. The key becomes the value.
# We only merge exact names. We never merge by substring, because
# "rose" is inside "rosemary", "rosewood" and "tuberose".
NOTE_VARIANTS = {
    "cedar": "cedarwood",
    "waterlily": "water lily",
    "sourmilk": "sour milk",
    "ambrox": "ambroxan",
}


def normalize_note(note):
    """Clean one note name: lowercase, no ® or ™, single spaces, merged variants."""
    note = note.lower()
    note = note.replace("®", "").replace("™", "")
    note = re.sub(r"\s+", " ", note).strip()
    if note in NOTE_VARIANTS:
        note = NOTE_VARIANTS[note]
    return note


def normalize_note_list(notes):
    """Clean a full cell such as "Bergamot, Lemon". Return "bergamot, lemon".

    A missing cell gives an empty string. A note that occurs twice is kept once.
    """
    if not isinstance(notes, str):
        return ""
    cleaned = []
    for note in notes.split(","):
        note = normalize_note(note)
        if note != "" and note not in cleaned:
            cleaned.append(note)
    return ", ".join(cleaned)


def clean(raw):
    """Clean the raw table. Return the clean table and a log of the row counts."""
    log = {"raw_rows": len(raw)}

    # The scraper repeated the CSV header as data rows. Remove these rows.
    is_header = (raw["Name"] == "Name") & (raw["Brand"] == "Brand")
    df = raw[~is_header]
    log["dropped_header_rows"] = int(is_header.sum())

    # The URL identifies a perfume. Keep the first row for each URL.
    rows_before = len(df)
    df = df.drop_duplicates(subset="URL")
    log["dropped_duplicate_urls"] = rows_before - len(df)

    # Build the cleaned table. Main_Accords is used here only to get the family.
    out = pd.DataFrame()
    out["name"] = df["Name"]
    out["brand"] = df["Brand"]
    out["url"] = df["URL"]
    for raw_column, new_column in NOTE_COLUMNS.items():
        out[new_column] = df[raw_column].apply(normalize_note_list)
    out["family"] = df["Main_Accords"].apply(derive_family)

    # Drop the rows that have no notes in all three stages.
    has_notes = (out["top_notes"] != "") | (out["mid_notes"] != "") | (out["base_notes"] != "")
    log["dropped_no_notes"] = int((~has_notes).sum())
    out = out[has_notes]

    # Drop the rows that have no family.
    has_family = out["family"].notna()
    log["dropped_no_family"] = int((~has_family).sum())
    out = out[has_family].reset_index(drop=True)

    log["clean_rows"] = len(out)
    log["family_counts"] = out["family"].value_counts().to_dict()
    return out, log


def main():
    # Read Number as text, because it has leading zeros.
    raw = pd.read_csv(RAW_PATH, dtype={"Number": str}, encoding="utf-8")
    out, log = clean(raw)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False, encoding="utf-8")
    LOG_PATH.write_text(json.dumps(log, indent=2), encoding="utf-8")

    for key, value in log.items():
        print(f"{key}: {value}")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
