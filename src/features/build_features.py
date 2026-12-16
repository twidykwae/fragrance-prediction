"""Turn the notes into model features: one 0/1 column per note per stage."""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

STAGES = ["top", "mid", "base"]


def split_notes(notes: str) -> list:
    """Turn "bergamot, lemon" into ["bergamot", "lemon"]. An empty cell gives []."""
    if notes == "":
        return []
    return notes.split(", ")


def stage_notes(df: pd.DataFrame, stages: list) -> list:
    """Put the notes of the chosen stages in one list, with the stage in front of each note.

    Example: top "bergamot", mid "rose" -> "top_bergamot, mid_rose".
    The prefix keeps "top_rose" and "base_rose" apart, so each stage keeps its own columns.
    """
    joined = []
    for index in range(len(df)):
        notes = []
        for stage in stages:
            for note in split_notes(df[stage + "_notes"].iloc[index]):
                notes.append(stage + "_" + note)
        joined.append(", ".join(notes))
    return joined


def make_note_counter(min_count: int) -> CountVectorizer:
    """Make the tool that turns the note list into 0/1 columns (one column per note).

    It learns its note list in fit(), so inside a Pipeline it only sees train rows.
    A note gets a column only if at least min_count train perfumes have it.
    """
    return CountVectorizer(analyzer=split_notes, binary=True, min_df=min_count)


if __name__ == "__main__":
    from src.data.load_data import load_processed_data

    train = load_processed_data("data/processed/train.csv")
    counter = make_note_counter(1)
    features = counter.fit_transform(stage_notes(train, STAGES))
    print("train perfumes:", features.shape[0], "| note columns:", features.shape[1])
