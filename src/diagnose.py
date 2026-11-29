"""Why is macro-F1 low? Run from the project root: python -m src.diagnose

Five checks on VAL, with the best LogReg setting (min_count 1, C 0.1, balanced):
1. Label consistency: do perfumes with almost the same notes have the same family?
   For each val perfume we find the most similar train perfume (Jaccard on the notes).
   If even very similar perfumes often have different families, no model can do well.
2. Input size: does the score change with the number of notes?
3. Blends: is the score lower when the first two accords are from different families?
4. What the model learned: the notes with the biggest weight for each family.
5. Unseen notes: how many val notes never occur in train?
Main_Accords is used here only to sort perfumes into "pure" and "blend". It is not a feature.
FAMILY_SET picks the target: "four" (main, Michael Edwards wheel) or "six" (finer split).
The test set is not used here.
"""

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors

from src.family_map import ACCORD_TO_FAMILY, SIX_TO_FOUR
from src.utils import build_features

SEED = 42
STAGES = ["top", "mid", "base"]
# The main target is the four Michael Edwards families. Set "six" for the finer split.
# The best LogReg setting is the same for both targets.
FAMILY_SET = "four"
SUFFIX = "_four"
if FAMILY_SET == "six":
    SUFFIX = ""

# 1. Load the data and fit the best LogReg on train
train = pd.read_csv("data/processed/train.csv", keep_default_na=False)
val = pd.read_csv("data/processed/val.csv", keep_default_na=False)
if FAMILY_SET == "four":
    train["family"] = train["family"].map(SIX_TO_FOUR)
    val["family"] = val["family"].map(SIX_TO_FOUR)
X_train, X_val, column_names = build_features(train, val, STAGES, 1)
model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000, random_state=SEED)
model.fit(X_train, train["family"])
pred = model.predict(X_val)
true = val["family"].to_numpy(dtype=str)
correct = pred == true
print("val macro-F1", round(f1_score(true, pred, average="macro"), 3), "accuracy", round(correct.mean(), 3))

# 2. Check 1: the most similar train perfume of each val perfume
finder = NearestNeighbors(n_neighbors=1, metric="jaccard", algorithm="brute", n_jobs=-1)
finder.fit(X_train.toarray().astype(bool))
distances, neighbors = finder.kneighbors(X_val.toarray().astype(bool))
similarity = 1 - distances[:, 0]
neighbor_family = train["family"].to_numpy(dtype=str)[neighbors[:, 0]]
bands = pd.cut(similarity, [0, 0.3, 0.5, 0.7, 0.9, 1.0001], right=False)
check1 = pd.DataFrame({"similarity": bands, "same_family": neighbor_family == true, "model_correct": correct})
check1 = check1.groupby("similarity", observed=True).agg(
    perfumes=("same_family", "size"),
    neighbor_has_same_family=("same_family", "mean"),
    logreg_correct=("model_correct", "mean"),
)
print("\n1. Similarity to the closest train perfume (Jaccard of the notes)")
print(check1.round(3).to_string())

# 3. Check 2: score by the number of notes
note_count = np.zeros(len(val), dtype=int)
for stage in STAGES:
    for row_number, notes in enumerate(val[stage + "_notes"]):
        if notes != "":
            note_count[row_number] += len(notes.split(", "))
count_bands = pd.cut(note_count, [0, 4, 7, 10, 15, 100], right=False)
check2 = pd.DataFrame({"notes": count_bands, "model_correct": correct})
check2 = check2.groupby("notes", observed=True)["model_correct"].agg(["size", "mean"])
print("\n2. Number of notes -> LogReg accuracy")
print(check2.round(3).to_string())

# 4. Check 3: pure perfumes (first two mapped accords in one family) against blends
raw = pd.read_csv("data/raw/parfumo_data_clean.csv", usecols=["URL", "Main_Accords"])
raw = raw.drop_duplicates("URL").set_index("URL")["Main_Accords"]
is_pure = []
for accords in val["url"].map(raw):
    families = []
    for accord in str(accords).split(","):
        accord = accord.strip()
        if accord in ACCORD_TO_FAMILY:
            family = ACCORD_TO_FAMILY[accord]
            # With four families, gourmand + oriental is one family, so that perfume is pure
            if FAMILY_SET == "four":
                family = SIX_TO_FOUR[family]
            families.append(family)
    is_pure.append(len(families) >= 2 and families[0] == families[1])
is_pure = np.array(is_pure)
print("\n3. Pure perfumes vs blends (share pure:", round(is_pure.mean(), 3), ")")
for label, mask in [("pure", is_pure), ("blend", ~is_pure)]:
    macro_f1 = f1_score(true[mask], pred[mask], average="macro")
    print(label, "perfumes", mask.sum(), "accuracy", round(correct[mask].mean(), 3), "macro-F1", round(macro_f1, 3))

# 5. Check 4: the 8 notes with the biggest weight for each family
column_names = np.array(column_names)
print("\n4. Strongest notes for each family (LogReg weights)")
for row_number, family in enumerate(model.classes_):
    order = np.argsort(model.coef_[row_number])[::-1]
    print(family.ljust(15), ", ".join(column_names[order[:8]]))

# 6. Check 5: val notes that never occur in train (they get no column)
seen = set(column_names)
total = 0
unseen = 0
for stage in STAGES:
    for notes in val[stage + "_notes"]:
        if notes != "":
            for note in notes.split(", "):
                total += 1
                if stage + "_" + note not in seen:
                    unseen += 1
print("\n5. Val notes not seen in train:", round(unseen / total, 3))

# 7. Save check 1, the main table
os.makedirs("reports", exist_ok=True)
check1.to_csv("reports/diagnose_similarity" + SUFFIX + ".csv")
