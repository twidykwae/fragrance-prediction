"""Small helpers that many files use."""

import json


def save_json(data: dict, file_path: str) -> None:
    """Save a dict as a readable JSON file."""
    with open(file_path, "w", encoding="utf-8") as out_file:
        json.dump(data, out_file, indent=2)
