"""The few functions that more than one file uses (src/ scripts and tests/)."""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.family_map import ACCORD_TO_FAMILY

# Different spellings of the same note. The left name becomes the right name.
# We only merge exact names. We never merge by substring, because
# "rose" is inside "rosemary", "rosewood" and "tuberose".
NOTE_VARIANTS = {
    "cedar": "cedarwood",
    "waterlily": "water lily",
    "sourmilk": "sour milk",
    "ambrox": "ambroxan",
}


def derive_family(main_accords):
    """Return the family of the first accord that has one. Return None if none has."""
    # A missing cell is not text, so it has no family
    if not isinstance(main_accords, str):
        return None
    # The list is in order of strength, so the first match is the main character
    for accord in main_accords.split(","):
        accord = accord.strip()
        if accord in ACCORD_TO_FAMILY:
            return ACCORD_TO_FAMILY[accord]
    return None


def derive_family_ranking(main_accords):
    """Return all families of the accords, in accord order, each one time. Example: "woody; gourmand"."""
    if not isinstance(main_accords, str):
        return ""
    ranking = []
    for accord in main_accords.split(","):
        accord = accord.strip()
        if accord in ACCORD_TO_FAMILY and ACCORD_TO_FAMILY[accord] not in ranking:
            ranking.append(ACCORD_TO_FAMILY[accord])
    return "; ".join(ranking)


def derive_families(main_accords):
    """Return the families of the first two accords that have one. Example: "woody; gourmand".

    This is the multi-label target: a blend gets both of its main families.
    A perfume whose two main accords are in one family gets only that family.
    The first family is always the single-label family (derive_family).
    """
    if not isinstance(main_accords, str):
        return ""
    families = []
    accords_used = 0
    for accord in main_accords.split(","):
        accord = accord.strip()
        # Accords without a family (Synthetic) are skipped and do not count
        if accord not in ACCORD_TO_FAMILY:
            continue
        accords_used = accords_used + 1
        if ACCORD_TO_FAMILY[accord] not in families:
            families.append(ACCORD_TO_FAMILY[accord])
        if accords_used == 2:
            break
    return "; ".join(families)


def normalize_note(note):
    """Clean one note name, so that one note has only one spelling."""
    note = note.lower()
    note = note.replace("®", "")
    note = note.replace("™", "")
    # Remove extra spaces inside the name and at the ends
    note = " ".join(note.split())
    if note in NOTE_VARIANTS:
        note = NOTE_VARIANTS[note]
    return note


def normalize_note_list(notes):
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


def split_notes(notes):
    """Turn "bergamot, lemon" into ["bergamot", "lemon"]. An empty cell gives []."""
    if notes == "":
        return []
    return notes.split(", ")


def stage_notes(df, stages):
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


def make_note_counter(min_count):
    """Make the tool that turns the note list into 0/1 columns (one column per note).

    It learns its note list in fit(), so inside a Pipeline it only sees train rows.
    binary=True gives 1 or 0. A note gets a column only if min_count perfumes have it.
    """
    return CountVectorizer(analyzer=split_notes, binary=True, min_df=min_count)


def score_on_val(true_families, pred, labels):
    """Print the val scores and the per-family table. Return the scores as a dict."""
    scores = {
        "val_macro_f1": round(f1_score(true_families, pred, average="macro"), 4),
        "val_accuracy": round(accuracy_score(true_families, pred), 4),
    }
    print("Val:", scores)
    # Per-family results, so that small families are visible
    print(classification_report(true_families, pred, labels=labels, digits=3))
    matrix = confusion_matrix(true_families, pred, labels=labels)
    print("Confusion matrix (rows = true family, columns = predicted family):")
    print(pd.DataFrame(matrix, index=labels, columns=labels))
    scores["per_family"] = classification_report(true_families, pred, labels=labels, output_dict=True)
    scores["confusion_matrix"] = matrix.tolist()
    return scores


def make_folds(train, seed):
    """Split train into 5 folds for cross-validation. Return a list of (fit_rows, held_rows).

    Each fold keeps the family shares (stratified). One group (same perfume or
    identical notes, see src/split.py) is never in two folds, so no fold sees a copy.
    All model scripts use the same seed, so they all get the same 5 folds.
    """
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = []
    for fit_rows, held_rows in splitter.split(train, train["family"], train["group"]):
        folds.append((fit_rows, held_rows))
    return folds
