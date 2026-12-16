import os

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.load_data import load_processed_data


def split_dataset(df: pd.DataFrame, seed: int = 42) -> tuple:
    """Split the data 70 / 15 / 15 into train, validation and test sets."""
    # 1. Stratify by family, so each set has the same family shares.
    # Each perfume and each note set is in the data only one time, so no copy can cross sets.
    train_df, rest_df = train_test_split(df, test_size=0.30, stratify=df["family_four"], random_state=seed)
    # 2. Cut the other 30% in half
    val_df, test_df = train_test_split(rest_df, test_size=0.50, stratify=rest_df["family_four"], random_state=seed)
    return train_df, val_df, test_df


if __name__ == "__main__":
    pure = load_processed_data("data/processed/perfumes_pure.csv")
    train, val, test = split_dataset(pure)
    os.makedirs("data/processed", exist_ok=True)
    train.to_csv("data/processed/train.csv", index=False)
    val.to_csv("data/processed/val.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    print("train", len(train), "| val", len(val), "| test", len(test))
