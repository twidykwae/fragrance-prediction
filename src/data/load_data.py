import pandas as pd


def load_raw_data(file_path: str) -> pd.DataFrame:
    """Load the raw Parfumo file."""
    # Number has leading zeros and Release_Year is compared with text, so both stay text
    return pd.read_csv(file_path, dtype={"Number": str, "Release_Year": str})


def load_processed_data(file_path: str) -> pd.DataFrame:
    """Load a file from data/processed/."""
    # keep_default_na=False keeps an empty note stage as "" and not as NaN
    return pd.read_csv(file_path, keep_default_na=False)


def load_fragrantica_data(file_path: str) -> pd.DataFrame:
    """Load the pure Fragrantica perfumes (made outside this project, see README)."""
    # The file already has the same columns as data/processed/perfumes_clean.csv
    return pd.read_csv(file_path, keep_default_na=False)


if __name__ == "__main__":
    raw = load_raw_data("data/raw/parfumo_data_clean.csv")
    print(raw.head())
