"""Clean the raw Parfumo file. Run from the project root: python -m src.clean

Duplicate rules (each step below says which rule it does):
A. Remove rows that are the same in every column.
B. One perfume in many concentrations, with the same notes and the same family,
   becomes one row. Its concentrations are kept as a list in "concentration".
C. Versions of one perfume with different notes stay as separate rows.
D. Identical notes with different families are NOT fixed. We keep all of these rows.
   We set label_conflict = 1 and write them to label_conflicts.csv for review.
E. Notes that are similar but not identical stay as separate rows.
"""

import json
import os

import pandas as pd

from src.utils import derive_families, derive_family, derive_family_ranking, normalize_note_list

# Number is read as text, because it has leading zeros.
# Release_Year is read as text, because we compare it with the end of the name.
raw = pd.read_csv("data/raw/parfumo_data_clean.csv", dtype={"Number": str, "Release_Year": str})
log = {"raw_rows": len(raw)}

# 1. Remove the repeated header rows (the scraper wrote the header as data)
is_header = (raw["Name"] == "Name") & (raw["Brand"] == "Brand")
df = raw[~is_header]
log["dropped_header_rows"] = int(is_header.sum())

# 2. Rule A: remove rows that are the same in every column
rows_before = len(df)
df = df.drop_duplicates()
log["dropped_exact_duplicates"] = rows_before - len(df)

# 3. Remove duplicate URLs (one URL = one perfume).
# These pairs are not exact copies. One brand was scraped two times with
# different empty cells. We keep the first copy.
rows_before = len(df)
df = df.drop_duplicates("URL")
log["dropped_duplicate_urls"] = rows_before - len(df)

# 4. Find the real perfume name.
# When a concentration is given, the scraper adds " <brand> <year> <concentration>"
# to the name. Example: "Glicine Acca Kappa 2004 Eau de Parfum" is "Glicine".
# Without this step, two concentrations of one perfume look like two perfumes.
# One raw row has no name. It becomes "" so that the text steps work.
raw_names = df["Name"].fillna("")
base_names = []
for number, name, brand, year, concentration in zip(df["Number"], raw_names, df["Brand"], df["Release_Year"], df["Concentration"]):
    name = name.strip()
    if isinstance(concentration, str):
        # Remove the parts from the end in this order: concentration, year, brand
        for part in [concentration, year, brand]:
            if isinstance(part, str) and name.endswith(" " + part):
                name = name[: -len(part) - 1].strip()
    # The scraper moved a number at the start of the name into "Number".
    # Example: "165 Silence du Soir" became Number 165 + Name "Silence du Soir".
    # We put it back. Without it, Galimard "1" and "1747" both become "Galimard".
    if isinstance(number, str):
        name = number + " " + name
    base_names.append(name)

# 5. Start the clean table with the columns that identify a perfume
clean = pd.DataFrame()
clean["name"] = base_names
clean["brand"] = df["Brand"].values
clean["concentration"] = df["Concentration"].fillna("").values
clean["url"] = df["URL"].values

# 6. Clean the note names, so that one note has only one spelling
clean["top_notes"] = df["Top_Notes"].apply(normalize_note_list).values
clean["mid_notes"] = df["Middle_Notes"].apply(normalize_note_list).values
clean["base_notes"] = df["Base_Notes"].apply(normalize_note_list).values

# 7. Make the target. Main_Accords is not copied, so it cannot become a feature.
clean["family"] = df["Main_Accords"].apply(derive_family).values
# 7a. All families of the accords, in order ("woody; gourmand; oriental").
# This is for evaluation only (top-2 / top-3 checks). It is never a feature.
clean["family_ranking"] = df["Main_Accords"].apply(derive_family_ranking).values
# 7b. The multi-label target: the families of the first two accords ("woody; gourmand").
# A blend gets both families. It is a target only, never a feature.
clean["families"] = df["Main_Accords"].apply(derive_families).values

# 8. Remove perfumes with no notes in all three stages (they have no features)
has_notes = (clean["top_notes"] != "") | (clean["mid_notes"] != "") | (clean["base_notes"] != "")
log["dropped_no_notes"] = int((~has_notes).sum())
clean = clean[has_notes]

# 9. Remove perfumes with no family (they have no target)
has_family = clean["family"].notna()
log["dropped_no_family"] = int((~has_family).sum())
clean = clean[has_family]

# 10. Rule B: merge versions of one perfume with the same notes and the same family.
# They give the model the same input and the same answer many times.
# That gives one perfume too much weight. So they become one row.
perfume = clean["name"].str.lower() + " | " + clean["brand"].str.lower().str.strip()
notes = clean["top_notes"] + " # " + clean["mid_notes"] + " # " + clean["base_notes"]
clean["row_key"] = perfume + " | " + notes + " | " + clean["family"]

# 10a. Collect all concentrations of each group, so that we do not lose them
concentrations = {}
for key, concentration in zip(clean["row_key"], clean["concentration"]):
    if key not in concentrations:
        concentrations[key] = []
    if concentration != "" and concentration not in concentrations[key]:
        concentrations[key].append(concentration)
joined = {}
for key in concentrations:
    joined[key] = "; ".join(concentrations[key])

# 10b. Keep the first row of each group and give it the full concentration list
is_repeat = clean["row_key"].duplicated()
log["merged_same_notes_same_family"] = int(is_repeat.sum())
clean = clean[~is_repeat].copy()
clean["concentration"] = clean["row_key"].map(joined)
clean = clean.drop(columns="row_key")

# 11. Rule D: flag identical notes that have more than one family.
# The notes are the same, so the model cannot tell these rows apart.
# We do not pick one family here. The decision is open (see label_conflicts.csv).
notes = clean["top_notes"] + " # " + clean["mid_notes"] + " # " + clean["base_notes"]
families_per_notes = clean.groupby(notes)["family"].nunique()
conflict_notes = families_per_notes[families_per_notes > 1].index
clean["label_conflict"] = notes.isin(conflict_notes).astype(int)
log["label_conflict_note_sets"] = len(conflict_notes)
log["label_conflict_rows"] = int(clean["label_conflict"].sum())

# 11a. Count the conflicts inside one perfume (for example EDP floral, EDT fresh)
perfume = clean["name"].str.lower() + " | " + clean["brand"].str.lower().str.strip()
families_per_perfume_notes = clean.groupby([perfume, notes])["family"].nunique()
log["label_conflict_inside_one_perfume"] = int((families_per_perfume_notes > 1).sum())

# 12. Save the clean table, the conflict list and the row counts
log["clean_rows"] = len(clean)
log["family_counts"] = clean["family"].value_counts().to_dict()
os.makedirs("data/processed", exist_ok=True)
clean.to_csv("data/processed/perfumes_clean.csv", index=False)
conflicts = clean[clean["label_conflict"] == 1].copy()
conflicts["note_set"] = notes[clean["label_conflict"] == 1]
conflicts = conflicts.sort_values(["note_set", "family"])
conflicts.to_csv("data/processed/label_conflicts.csv", index=False)
with open("data/processed/cleaning_log.json", "w", encoding="utf-8") as log_file:
    json.dump(log, log_file, indent=2)

# 13. Print the counts, so that we see how many rows each step removed
for step in log:
    print(step, log[step])
