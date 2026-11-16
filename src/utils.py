"""The few functions that more than one file uses (src/clean.py and tests/)."""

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
