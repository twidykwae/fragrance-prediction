"""Split the clean data into train, validation and test sets (70 / 15 / 15).

Run from the project root:  python -m src.split

Two rules:
1. Stratified: each set has about the same share of each family.
2. Grouped: rows with the same name and brand go into the same set.
   These rows are versions of one perfume with almost the same notes.
   If one version is in train and one is in test, the test score is too good.

How it works: we split the GROUPS, not the rows. Each group gets one family
label (the family of its first row). Then each row follows its group.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
CLEAN_PATH = DATA_DIR / "perfumes_clean.csv"


def make_group_key(df):
    """Return one key per row. Rows with the same name and brand get the same key."""
    name = df["name"].fillna("").str.lower().str.strip()
    brand = df["brand"].fillna("").str.lower().str.strip()
    return name + " | " + brand


def split_data(df, seed=SEED):
    """Return (train, val, test). No name+brand group is in more than one set."""
    df = df.copy()
    df["group"] = make_group_key(df)

    # One row per group, with the family of the first row of the group.
    groups = df.drop_duplicates(subset="group")[["group", "family"]]

    # First split: 70% train, 30% rest.
    train_groups, rest_groups = train_test_split(
        groups, test_size=0.30, stratify=groups["family"], random_state=seed
    )
    # Second split: cut the rest in half. This gives 15% validation and 15% test.
    val_groups, test_groups = train_test_split(
        rest_groups, test_size=0.50, stratify=rest_groups["family"], random_state=seed
    )

    train = df[df["group"].isin(train_groups["group"])].drop(columns="group")
    val = df[df["group"].isin(val_groups["group"])].drop(columns="group")
    test = df[df["group"].isin(test_groups["group"])].drop(columns="group")
    return train, val, test


def main():
    # keep_default_na=False keeps an empty note stage as "" and not as NaN.
    df = pd.read_csv(CLEAN_PATH, encoding="utf-8", keep_default_na=False)
    train, val, test = split_data(df)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(DATA_DIR / f"{name}.csv", index=False, encoding="utf-8")
        share = len(part) / len(df) * 100
        print(f"{name}: {len(part)} rows ({share:.1f}%)")
        print(part["family"].value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
