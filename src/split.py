"""Split the clean data 70 / 15 / 15. Run from the project root: python -m src.split

Versions of one perfume (same name and brand) have almost the same notes.
If one version is in train and one is in test, the test score is too good.
So we split the groups, not the rows.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
# keep_default_na=False keeps an empty note stage as "" and not as NaN
df = pd.read_csv("data/processed/perfumes_clean.csv", keep_default_na=False)

# 1. Same name + brand = same group
df["group"] = df["name"].str.lower().str.strip() + " | " + df["brand"].str.lower().str.strip()

# 2. One row per group, with its family
groups = df.drop_duplicates("group")[["group", "family"]]

# 3. Split the groups: 70% train, then cut the other 30% in half
train_g, rest_g = train_test_split(groups, test_size=0.30, stratify=groups["family"], random_state=SEED)
val_g, test_g = train_test_split(rest_g, test_size=0.50, stratify=rest_g["family"], random_state=SEED)

# 4. Each perfume goes where its group went
train = df[df["group"].isin(train_g["group"])]
val = df[df["group"].isin(val_g["group"])]
test = df[df["group"].isin(test_g["group"])]

# 5. Save and check
for name, part in [("train", train), ("val", val), ("test", test)]:
    part.drop(columns="group").to_csv(f"data/processed/{name}.csv", index=False)
    print(name, len(part), part["family"].value_counts(normalize=True).round(3).to_dict())
