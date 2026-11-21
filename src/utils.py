"""The few functions that more than one file uses (src/ scripts and tests/)."""

from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer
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


def build_features(train, other, stages, min_count):
    """Make the 0/1 note columns. Return (X_train, X_other, column_names).

    stages is a list such as ["top", "mid", "base"].
    The columns come from the train set only, so val and test stay unseen.
    A note gets a column only if at least min_count train perfumes have it.
    """
    train_blocks = []
    other_blocks = []
    column_names = []
    for stage in stages:
        # binary=True gives 1 or 0. min_df drops notes that are too rare.
        vectorizer = CountVectorizer(analyzer=split_notes, binary=True, min_df=min_count)
        # fit_transform learns the note list from train. transform only reuses it.
        train_blocks.append(vectorizer.fit_transform(train[stage + "_notes"]))
        other_blocks.append(vectorizer.transform(other[stage + "_notes"]))
        # The stage prefix keeps "top_rose" and "base_rose" apart
        for note in vectorizer.get_feature_names_out():
            column_names.append(stage + "_" + note)
    # Put the stages side by side. The result is sparse: it stores only the 1s.
    X_train = hstack(train_blocks).tocsr()
    X_other = hstack(other_blocks).tocsr()
    return X_train, X_other, column_names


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
