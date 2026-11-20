"""Map Parfumo accords to fragrance families. This file builds the target.

The dataset has no family column. Each perfume has a list of main accords.
Parfumo sorts the list by strength, so the first accord is the main character.
We use the first accord that has a family in the mapping below.
The function that does this is derive_family in src/utils.py.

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

Extra analysis: the four Michael Edwards families.
The main target has six families. For a second analysis, we merge them into
the four main families of the Michael Edwards Fragrance Wheel:
- gourmand -> oriental. The wheel puts sweet and vanilla scents in "soft oriental".
- green_aromatic -> fresh. The wheel lists green as a fresh subfamily.
  Our class is mostly Green (see above).
The other four families stay the same.
"""

# 1. The mapping: each family and the accords that belong to it
FAMILY_TO_ACCORDS = {
    "floral": ["Floral", "Powdery"],
    "woody": ["Woody", "Earthy", "Leathery", "Smoky", "Chypre"],
    "fresh": ["Fresh", "Citrus", "Aquatic", "Fruity"],
    "oriental": ["Oriental", "Spicy", "Resinous", "Animal"],
    "gourmand": ["Gourmand", "Sweet", "Creamy"],
    "green_aromatic": ["Green", "Fougère"],
}

# 2. The list of the six family names
FAMILIES = list(FAMILY_TO_ACCORDS)

# 3. Turn the table around (accord -> family), because we look up by accord
ACCORD_TO_FAMILY = {}
for family in FAMILY_TO_ACCORDS:
    for accord in FAMILY_TO_ACCORDS[family]:
        ACCORD_TO_FAMILY[accord] = family

# 4. Extra analysis: six families -> four Michael Edwards families
SIX_TO_FOUR = {
    "floral": "floral",
    "woody": "woody",
    "fresh": "fresh",
    "oriental": "oriental",
    "gourmand": "oriental",
    "green_aromatic": "fresh",
}
FOUR_FAMILIES = ["floral", "woody", "fresh", "oriental"]
