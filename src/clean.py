"""Clean the raw Parfumo file. Run from the project root: python -m src.clean"""

import json
import os

import pandas as pd

from src.utils import derive_family, normalize_note_list

# Number is read as text, because it has leading zeros
raw = pd.read_csv("data/raw/parfumo_data_clean.csv", dtype={"Number": str})
log = {"raw_rows": len(raw)}

# 1. Remove the repeated header rows (the scraper wrote the header as data)
is_header = (raw["Name"] == "Name") & (raw["Brand"] == "Brand")
df = raw[~is_header]
log["dropped_header_rows"] = int(is_header.sum())

# 2. Remove duplicate URLs (one URL = one perfume)
rows_before = len(df)
df = df.drop_duplicates("URL")
log["dropped_duplicate_urls"] = rows_before - len(df)

# 3. Start the clean table with the columns that identify a perfume
clean = pd.DataFrame()
clean["name"] = df["Name"]
clean["brand"] = df["Brand"]
clean["url"] = df["URL"]

# 4. Clean the note names, so that one note has only one spelling
clean["top_notes"] = df["Top_Notes"].apply(normalize_note_list)
clean["mid_notes"] = df["Middle_Notes"].apply(normalize_note_list)
clean["base_notes"] = df["Base_Notes"].apply(normalize_note_list)

# 5. Make the target. Main_Accords is not copied, so it cannot become a feature.
clean["family"] = df["Main_Accords"].apply(derive_family)

# 6. Remove perfumes with no notes in all three stages (they have no features)
has_notes = (clean["top_notes"] != "") | (clean["mid_notes"] != "") | (clean["base_notes"] != "")
log["dropped_no_notes"] = int((~has_notes).sum())
clean = clean[has_notes]

# 7. Remove perfumes with no family (they have no target)
has_family = clean["family"].notna()
log["dropped_no_family"] = int((~has_family).sum())
clean = clean[has_family]

# 8. Save the clean table and the row counts
log["clean_rows"] = len(clean)
log["family_counts"] = clean["family"].value_counts().to_dict()
os.makedirs("data/processed", exist_ok=True)
clean.to_csv("data/processed/perfumes_clean.csv", index=False)
with open("data/processed/cleaning_log.json", "w", encoding="utf-8") as log_file:
    json.dump(log, log_file, indent=2)

# 9. Print the counts, so that we see how many rows each step removed
for step in log:
    print(step, log[step])
