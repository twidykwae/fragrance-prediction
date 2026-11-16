"""Map Parfumo accords to fragrance families. This file builds the target.

The dataset has no family column. Each perfume has a list of main accords.
Parfumo sorts the list by strength, so the first accord is the main character.
We use the first accord that has a family in the mapping below.

The six families come from the project proposal.

Mapping decisions:

- floral: Floral, Powdery.
  Powdery perfumes are soft florals (iris, violet, rose). Their second accord
  is Floral in 38% of cases.

- woody: Woody, Earthy, Leathery, Smoky, Chypre.
  The Michael Edwards wheel puts leather in "dry woods" and chypre in
  "mossy woods". Earthy perfumes are mostly patchouli. Smoky perfumes are
  mostly incense and leather.

- fresh: Fresh, Citrus, Aquatic, Fruity.
  Citrus and Aquatic usually have Fresh as the second accord (49% and 46%).
  Fruity stays here because the Michael Edwards wheel lists fruity as a
  fresh subfamily.

- oriental: Oriental, Spicy, Resinous, Animal.
  Spicy is not a standard family, so it needs a home. Warm spices, resins
  and animalic notes are the core of the oriental (amber) family.

- gourmand: Gourmand, Sweet, Creamy.
  Sweet is not a standard family either. Gourmand perfumes have Sweet as the
  second accord in 51% of cases. Vanilla is the top note in all three.

- green_aromatic: Green, Fougère.
  Parfumo has no "Aromatic" accord. Fougère is the classic aromatic family,
  but it is very small. Green is the nearest large accord. The name
  "green_aromatic" tells the reader that this class is mostly Green.

- Synthetic has no family.
  It describes a material, not a scent direction. If Synthetic is first, we
  use the next accord that has a family. We drop the perfume only if no
  accord in its list has a family.
"""

FAMILY_TO_ACCORDS = {
    "floral": ["Floral", "Powdery"],
    "woody": ["Woody", "Earthy", "Leathery", "Smoky", "Chypre"],
    "fresh": ["Fresh", "Citrus", "Aquatic", "Fruity"],
    "oriental": ["Oriental", "Spicy", "Resinous", "Animal"],
    "gourmand": ["Gourmand", "Sweet", "Creamy"],
    "green_aromatic": ["Green", "Fougère"],
}

FAMILIES = list(FAMILY_TO_ACCORDS.keys())

# Accords that have no family on purpose.
UNMAPPED_ACCORDS = ["Synthetic"]

# Turn the table around: accord -> family.
ACCORD_TO_FAMILY = {}
for family, accords in FAMILY_TO_ACCORDS.items():
    for accord in accords:
        ACCORD_TO_FAMILY[accord] = family


def split_accords(main_accords):
    """Turn "Floral, Sweet" into ["Floral", "Sweet"]. Missing values give []."""
    if not isinstance(main_accords, str):
        return []
    accords = []
    for part in main_accords.split(","):
        part = part.strip()
        if part != "":
            accords.append(part)
    return accords


def derive_family(main_accords):
    """Return the family of the first accord that has one. Return None if none has."""
    for accord in split_accords(main_accords):
        if accord in ACCORD_TO_FAMILY:
            return ACCORD_TO_FAMILY[accord]
    return None
