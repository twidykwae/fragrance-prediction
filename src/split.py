"""Split the clean data 70 / 15 / 15. Run from the project root: python -m src.split

Versions of one perfume (same name and brand) have almost the same notes.
If one version is in train and one is in test, the test score is too good.
So we split the groups, not the rows.
src/clean.py removes the concentration from the name, so all concentrations
of one perfume have the same name and stay in one group.

Some different perfumes have the exact same notes (a flanker copies the note list).
These also go into one group, so the model is not tested on a note list it saw in train.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
# keep_default_na=False keeps an empty note stage as "" and not as NaN
df = pd.read_csv("data/processed/perfumes_clean.csv", keep_default_na=False)

# 1. Two rows belong together if they have the same name + brand, or the same notes
perfume = df["name"].str.lower().str.strip() + " | " + df["brand"].str.lower().str.strip()
notes = df["top_notes"] + " # " + df["mid_notes"] + " # " + df["base_notes"]

# 1a. Join the links into groups. Start with the perfume as the group name.
# Then each row takes the smallest group name of its linked rows.
# Repeat until nothing changes. A chain A-B-C then becomes one group.
df["group"] = perfume
changed = True
while changed:
    by_notes = df["group"].groupby(notes).transform("min")
    by_perfume = by_notes.groupby(perfume).transform("min")
    changed = (by_perfume != df["group"]).any()
    df["group"] = by_perfume
print("groups:", df["group"].nunique(), "| rows:", len(df))

# 2. One row per group, with its family
groups = df.drop_duplicates("group")[["group", "family"]]

# 3. Split the groups: 70% train, then cut the other 30% in half
train_g, rest_g = train_test_split(groups, test_size=0.30, stratify=groups["family"], random_state=SEED)
val_g, test_g = train_test_split(rest_g, test_size=0.50, stratify=rest_g["family"], random_state=SEED)

# 4. Each perfume goes where its group went
train = df[df["group"].isin(train_g["group"])]
val = df[df["group"].isin(val_g["group"])]
test = df[df["group"].isin(test_g["group"])]

# 5. Save and check. We keep the group column: the cross-validation inside train
# needs it, so that one group never sits in two folds.
for name, part in [("train", train), ("val", val), ("test", test)]:
    part.to_csv(f"data/processed/{name}.csv", index=False)
    print(name, len(part), part["family"].value_counts(normalize=True).round(3).to_dict())
