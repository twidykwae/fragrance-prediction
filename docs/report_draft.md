# Predicting Fragrance Families from Perfume Notes

SYS 411 Final Project. DRAFT.

All results are final. The test set was used one time.

---

## Abstract

We predict the fragrance family of a perfume from its notes.
We use the four families of the Michael Edwards fragrance wheel: floral, fresh, oriental, and woody.
The data has 20,523 perfumes from the Parfumo website.
Each perfume has top, middle, and base notes.
We compare Logistic Regression, k-Nearest Neighbors (kNN), and a neural network (MLP).

Logistic Regression is the best model. On the test set, its macro-F1 is 0.52.
A random guess gets 0.25.
The models learn real perfume knowledge. For example, vanilla and honey point to oriental.
But all three models stop at the same score.
We show that the main limit is the target, not the models and not the data cleaning.
Most perfumes are blends of two families, but the target gives each perfume one family.
61% of the wrong answers are the perfume's second family.
When the first or the second family counts as correct, macro-F1 increases to 0.81.

---

## 1. Introduction

A perfume has notes in three stages.
Top notes are the first smell. Middle notes come next. Base notes stay the longest.
Perfume experts also put each perfume into a family.
The Michael Edwards fragrance wheel is the standard system for this.
It has four main families: floral, fresh, oriental (also called "amber"), and woody.
Every perfume can go into one of these four families.

We ask: can a model learn the family from the notes alone?

### Research questions

1. How do Logistic Regression, kNN, and an MLP compare?
2. Which note stage (top, middle, or base) gives the most information?
3. How do dataset size, model complexity, and class imbalance change the results?

### Change from the proposal

The proposal used six families. They were the four Edwards families plus gourmand and aromatic.
We changed the main target to the four Edwards families, for two reasons:

- The Edwards wheel is a published standard. The six-family split was our own choice.
- On the wheel, gourmand is part of oriental, and aromatic is part of fresh.

Section 4.8 compares the two targets.

---

## 2. Data

### 2.1 Source

The data is the TidyTuesday Parfumo dataset (10 December 2024).
It has 59,325 rows. Each row is one perfume.
It has the notes of each stage and a list of "main accords" (for example "woody, spicy, amber").

### 2.2 The target: fragrance family

The dataset has no family column. So we made one.
We map each accord to a family of the Edwards wheel (file `src/family_map.py`).
The family of a perfume is the family of its first (strongest) accord.
For example, "Sweet", "Spicy", and "Resinous" map to oriental.
"Citrus", "Aquatic", and "Green" map to fresh.
"Synthetic" has no family, so we use the next accord.

**Leakage rule:** the accords make the target. So we never use them as features.

### 2.3 Cleaning

| Step | Rows |
|---|---|
| Raw rows | 59,325 |
| Header rows removed | −10 |
| Duplicate URLs removed | −35 |
| No notes | −28,128 |
| No family | −9,895 |
| Same perfume, same notes, merged into one row | −734 |
| **Clean rows** | **20,523** |

- We cleaned the note names. We changed them to lowercase and removed extra spaces and ® / ™.
- We merged only exact spelling variants, for example "cedar" and "cedarwood".
- Copies of one perfume in different concentrations (for example EDT and EDP) with the same notes became one row.

We cannot recover the dropped rows:
- The 28,128 rows with no notes have no features.
- 9,884 of the 9,895 rows with no family have no accords. The other 11 have only "Synthetic".

### 2.4 Data quality check

We checked the clean data for more problems. Section 4.6 tests if better cleaning improves the models.

| Check | Result |
|---|---|
| Same note with and without accents (praline / praliné) | 0 cases |
| Same note in singular and plural | 0 cases |
| Same note with different hyphens or spaces | 0 cases |
| Brand names with two spellings | 0 cases |
| Junk note names (numbers, "undisclosed") | 1 name, used 1 time |
| Note extraction forms ("rose absolute", "vanilla CO2") | 250 names, 1.3% of all notes |
| Unique note names | 3,609 (60% occur fewer than 5 times) |
| Notes per perfume | median 9, maximum 64 |

Parfumo already uses standard note names. So the notes are clean.

### 2.5 Families

| Family | Perfumes | Share |
|---|---|---|
| fresh | 6,539 | 32% |
| oriental | 6,249 | 30% |
| floral | 5,402 | 26% |
| woody | 2,333 | 11% |

The classes are not balanced. Woody is almost three times smaller than fresh.

---

## 3. Method

### 3.1 Features

Each note in each stage becomes one 0/1 column.
For example, `top_bergamot` = 1 if bergamot is a top note.
Stages stay separate, so `top_rose` and `base_rose` are different columns.
There are about 5,300 columns.
We make the note list from the training data only. This prevents leakage.

### 3.2 Split

| Set | Rows | Use |
|---|---|---|
| Train | 14,393 (70%) | Fit the models and tune them with cross-validation |
| Validation | 3,068 (15%) | Compare the models |
| Test | 3,062 (15%) | One final score at the end |

The split keeps the family shares the same in each set.
Copies of one perfume always go into the same set.
Perfumes with identical notes also go into the same set.
Without this rule, the model could see a perfume in train and its copy in test.

### 3.3 Models

- **Logistic Regression.** A linear model. Each note gets a weight for each family.
  We use balanced class weights. Then an error on a small family costs more.
- **kNN.** It finds the 21 most similar perfumes in train and lets them vote.
  We use Jaccard similarity: notes in common divided by all notes.
- **MLP.** A neural network with one hidden layer of 64 units.
  It stops training when the validation score stops improving (early stopping).

### 3.4 Tuning

We tune each model with 5-fold cross-validation (CV) inside train.
The model trains on 4 parts and is scored on the 5th part. This repeats 5 times.
The setting with the best mean score wins.
Then we train the winner on all of train and score it one time on validation.

### 3.5 Metrics

The main metric is **macro-F1**.
F1 combines precision and recall for one family.
Macro-F1 is the mean F1 of the four families. Each family counts the same.
So a model cannot get a high score if it ignores woody, the smallest family.
We also report accuracy and the result for each family.

### 3.6 Baselines: what does "good" mean here?

A score has meaning only next to a baseline.

| Baseline | Accuracy | Macro-F1 |
|---|---|---|
| Always say "fresh" (the biggest family) | 0.32 | 0.12 |
| Random guess with the family shares | 0.28 | 0.25 |

---

## 4. Results

### 4.1 Model comparison (research question 1)

Validation set, four families:

| Model | CV macro-F1 (mean ± std) | Val macro-F1 | Val accuracy |
|---|---|---|---|
| Random guess | — | 0.25 | 0.28 |
| **Logistic Regression** | **0.518 ± 0.013** | **0.507** | 0.534 |
| kNN | 0.461 ± 0.008 | 0.451 | 0.512 |
| MLP | 0.501 ± 0.009 | 0.484 | **0.550** |

- All three models are about twice as good as chance.
- Logistic Regression has the best macro-F1. The MLP has the best accuracy (section 4.7 explains why).
- The validation score is close to the CV score for each model. So the tuning did not overfit.

### 4.2 Results for each family

Validation F1 for each family:

| Family | Val perfumes | LogReg | kNN | MLP |
|---|---|---|---|---|
| fresh | 985 | 0.61 | 0.58 | **0.63** |
| floral | 808 | **0.59** | 0.53 | 0.57 |
| oriental | 929 | 0.48 | 0.49 | **0.55** |
| woody | 346 | **0.34** | 0.20 | 0.20 |

- Fresh and floral are the easiest families.
- Woody is the hardest. It is the smallest family.
  Woody also shares notes such as oud and patchouli with oriental.

### 4.3 What did the model learn?

The notes with the biggest Logistic Regression weight for each family:

| Family | Strongest notes |
|---|---|
| floral | damask rose, Turkish rose, peony, jasmine, tuberose |
| fresh | aquatic notes, mint, marine notes, green tea, passion fruit, mango |
| oriental | vanilla, bourbon vanilla, almond, honey, praline, cinnamon, chocolate |
| woody | oud, cedarwood, Virginia cedar, leather, gaiac wood, patchouli |

These notes match the Edwards wheel. So the model learns real perfume knowledge.

### 4.4 Why is the score not higher?

A macro-F1 of 0.51 can look low. We did checks to find the cause.

**Check 1: Are the wrong answers near misses?**
Most perfumes have more than one family in their accord list.
We counted an answer as correct if it is the first OR the second family ("top-2").

| Model | Top-1 hit rate | Top-2 hit rate | Top-2 macro-F1 |
|---|---|---|---|
| LogReg | 0.53 | 0.82 | 0.81 |
| kNN | 0.51 | 0.77 | 0.72 |
| MLP | 0.55 | 0.83 | 0.78 |

61% of the LogReg wrong answers are the perfume's second family.
So many "errors" are reasonable answers for a blended perfume.

**Check 2: Are blends harder?**
Only 32% of validation perfumes are "pure".
In a pure perfume, the first two accords are in the same family.

| Group | Perfumes | Accuracy | Macro-F1 |
|---|---|---|---|
| Pure perfumes | 989 | 0.69 | 0.59 |
| Blended perfumes | 2,079 | 0.46 | 0.44 |

The model is much better when the family is clear.

**Check 3: Do similar perfumes have the same family?**
For each validation perfume, we found the most similar train perfume.

| Similarity of notes | Perfumes | Same family |
|---|---|---|
| Less than 0.5 | 2,363 (77%) | 38% |
| 0.5 to 0.7 | 401 | 44% |
| 0.7 or more | 304 | 82% |

When the notes are almost the same, the family is almost always the same.
But 77% of perfumes have no close match in train. Most note combinations are unique.

**Check 4: Is the input too small or unknown?**
- Only 1.6% of validation notes are not in train.
- 99.8% of perfumes have all three stages. The median is 9 notes.
- Some perfumes have identical notes but different families (conflicting labels).
  Without them, validation macro-F1 changes by only 0.002.

### 4.5 Model complexity and dataset size (research question 3)

**Model complexity.** We changed one setting at a time and measured train and validation error.
Error = 1 − macro-F1. This check used the six families.
The four families use the same models and settings, so we expect the same pattern.

![Train vs validation error](../reports/figures/error_curves_overview.png)

- **Logistic Regression (C):** a clear U shape. A small C underfits and a large C overfits.
  The best value is C = 0.1.
- **MLP (epochs, hidden units):** train error drops a lot, but validation error stays flat.
  A bigger network only memorizes the training data.
- **kNN (k):** validation error stays almost the same for each k.
- **All models:** validation error stops at the same level. No setting goes below it.
**Dataset size (learning curves, four families).** We trained each model on 10% to 100% of the training data.
The validation score is the mean of the 5 CV folds.

| Training perfumes | LogReg | kNN | MLP |
|---|---|---|---|
| 1,151 (10%) | 0.454 | 0.373 | 0.429 |
| 2,878 (25%) | 0.485 | 0.401 | 0.439 |
| 5,757 (50%) | 0.499 | 0.428 | 0.464 |
| 8,635 (75%) | 0.507 | 0.442 | 0.476 |
| 11,514 (100%) | 0.518 | 0.463 | 0.503 |

![Learning curve, Logistic Regression](../reports/figures/learning_logreg_four.png)

- All three models still improve a little with more data.
- The gain gets smaller: 10 times more data gives LogReg only +0.06.
  The last 25% of the data gives +0.011.
- The LogReg train score falls (0.72 → 0.61) and the validation score rises. The gap gets smaller.
- kNN has a train score near 0.97 at every size. Each train perfume is its own nearest neighbor.
  So the kNN train score does not tell us about overfitting.

Three very different models stop at the same level.
More complexity does not help. More data helps, but each new perfume helps less.

### 4.6 Can better cleaning help?

We tested the best ideas from the data quality check (section 2.4).
Each idea used Logistic Regression and the same 5 CV folds as the tuning.
We compared each idea with the current features on each fold.

| Idea | CV macro-F1 | Change | Folds better |
|---|---|---|---|
| Current features | 0.515 | — | — |
| Merge extraction forms ("rose absolute" → "rose") | 0.516 | +0.001 | 4 of 5 |
| Also add "base material" columns ("Turkish rose" also counts as "rose") | 0.520 | +0.005 | 4 of 5 |
| Also add "any stage" columns (the note is in any stage) | 0.520 | +0.006 | 4 of 5 |
| All of the above | 0.525 | +0.010 | 5 of 5 |

- Merging the extraction forms gives no gain.
- The extra columns give a small gain of 0.01. All 5 folds improve.
- But 0.01 is smaller than the normal difference between folds (0.013).

We also tried a much stricter cleaning in a separate copy of the project.
It removed all conflicting labels, kept one row per perfume and one row per note set (18,064 rows).

| Train data | Score on the normal val set |
|---|---|
| Normal cleaning | 0.507 |
| Strict cleaning | 0.497 |

Strict cleaning does not make the model better.
Scores increase only when the validation set is also cleaned. That makes the test easier, not the model better.

So better cleaning does not remove the limit. The limit is in the target (section 4.4).

### 4.7 Class imbalance (research question 3)

Woody is the smallest family (11%). Woody recall is the share of real woody perfumes that the model finds:

| Model | Class weights | Woody recall | Woody F1 |
|---|---|---|---|
| LogReg | balanced | **0.44** | **0.34** |
| kNN | none | 0.12 | 0.19 |
| MLP | none | 0.12 | 0.19 |

![Recall per family](../reports/figures/imbalance_recall_four.png)

- Logistic Regression uses balanced class weights. kNN and the MLP do not.
- kNN and the MLP find only 1 in 8 woody perfumes. Big families win their votes.
- For the big families, the three models are close (recall 0.59 to 0.65).

Balanced weights have a cost:
- LogReg finds fewer oriental perfumes (recall 0.41, MLP 0.60).
- Many of its "woody" answers are wrong (woody precision 0.28).
  203 oriental perfumes get the answer "woody".

This explains why LogReg wins on macro-F1 but the MLP wins on accuracy.
LogReg gives up some accuracy on big families to find more woody perfumes.

### 4.8 Four families compared with six families

We ran every model with both targets. The six families add gourmand and green/aromatic.

**What increased with four families:**

| | Six | Four | Change |
|---|---|---|---|
| LogReg macro-F1 | 0.41 | 0.51 | +0.10 |
| kNN macro-F1 | 0.36 | 0.45 | +0.09 |
| MLP macro-F1 | 0.39 | 0.48 | +0.09 |
| LogReg top-2 macro-F1 | 0.67 | 0.81 | +0.14 |
| Share of pure perfumes | 23% | 32% | +9 points |
| Wrong answers that are the second family | 46% | 61% | +15 points |

The two largest six-family confusions disappear.
They are gourmand vs. oriental and aromatic vs. fresh. The Edwards wheel puts each pair in one family.

**Why this is not a better model:**

| | Six | Four |
|---|---|---|
| Chance macro-F1 | 0.16 | 0.25 |
| LogReg gain over chance | +0.25 | +0.26 |
| Top-2 gain over chance | +0.34 | +0.32 |

With fewer families, a random guess also scores higher.
The gain over chance stays the same. So the models do not learn more with four families.
Four families is a coarser question, not a better model.

**What decreased with four families:**
- Woody F1 decreased for kNN (0.25 → 0.20) and for the MLP (0.30 → 0.20).
  Woody did not change, but oriental and fresh became larger. So woody loses more votes.
  Logistic Regression stayed the same (0.33 → 0.34), because of its balanced class weights.
- The model cannot separate a vanilla gourmand from a spicy oriental.

### 4.9 Note stages (research question 2)

We trained each model on 7 stage subsets: top, middle, base, each pair, and all three.
Each model keeps its best setting from section 4.1. We did not tune again.

CV macro-F1 (mean of 5 folds). Chance is 0.25.

| Stages used | LogReg | kNN | MLP |
|---|---|---|---|
| top | 0.415 | 0.391 | 0.382 |
| **middle** | **0.446** | **0.422** | **0.430** |
| base | 0.390 | 0.354 | 0.351 |
| top + middle | 0.485 | 0.456 | 0.458 |
| top + base | 0.463 | 0.417 | 0.432 |
| middle + base | 0.484 | 0.432 | 0.454 |
| **all three** | **0.518** | **0.461** | **0.501** |

![Stage results](../reports/figures/stages_four.png)

- **Middle notes are the most useful single stage** for all three models.
- **Base notes are the least useful single stage** for all three models.
- Each extra stage improves the score. All three stages together are the best.
- The order is the same for all three models. So this is a property of the data, not of one model.
- The fold spread is about 0.01. The gaps between single stages (0.03 to 0.06) are larger. So they are real.

A possible reason (our interpretation):
- Middle notes are the "heart" of a perfume. Rose, jasmine, and peony are middle notes.
- A few base notes occur in many perfumes of all families.
  Musk is a base note in 41% of train perfumes, sandalwood in 30%, vanilla in 27%, and amber in 26%.
  A common note does not help to separate the families.
- The base stage also has the fewest different notes (1,429). The middle stage has the most (2,048).

### 4.10 Multi-label target: a perfume can have two families

Sections 4.4 and 4.8 show that most perfumes are blends.
So we also tried a target that allows two families.

**The target.** We take the families of the first two accords that have a family.
- Accords "Woody, Sweet" give {woody, oriental}. This perfume is a blend.
- Accords "Woody, Earthy" give {woody}. This perfume is pure.
- 67.5% of train perfumes have two families.

**The models.** Each model gives a yes/no answer for each of the four families.
- Logistic Regression: one yes/no model for each family (one-vs-rest).
  The normal (multinomial) model gives probabilities that add up to 1. So it can choose only one family.
  Four separate yes/no models can say "yes" to woody and to oriental at the same time.
- kNN and the MLP accept a yes/no answer for each family directly.
- Each model keeps its best setting from section 4.1. We did not tune again.

**The scores.**
- Macro-F1: the F1 of each family (yes/no), then the mean of the four.
- Exact match: the share of perfumes where the predicted set of families is exactly right.
- Chance: the same answers, shuffled between perfumes.

| Model | CV macro-F1 | Val macro-F1 | Chance | Gain over chance | Exact match | Chance |
|---|---|---|---|---|---|---|
| **LogReg** | **0.683** | **0.689** | 0.428 | **+0.26** | 0.354 | 0.115 |
| kNN | 0.603 | 0.594 | 0.388 | +0.21 | 0.339 | 0.136 |
| MLP | 0.653 | 0.651 | 0.403 | +0.25 | **0.373** | 0.141 |

Val F1 for each family:

| Family | LogReg | kNN | MLP |
|---|---|---|---|
| fresh | **0.77** | 0.72 | **0.77** |
| floral | **0.72** | 0.66 | 0.70 |
| oriental | 0.71 | 0.69 | **0.73** |
| woody | **0.57** | 0.31 | 0.41 |

![Multi-label results](../reports/figures/multilabel_four.png)

**What this shows:**
- The scores are higher than single-label (LogReg 0.69 vs. 0.51).
- But chance is also higher, because there are more "yes" answers to hit.
- The gain over chance is about the same as single-label (LogReg +0.26 in both).
- So the multi-label target describes blends better. The models do not learn more.
- Logistic Regression is again the best model. Woody is again the weakest family.

---

## 5. Final test result

We used the test set one time, after all choices were final.
Logistic Regression was the chosen model before the test, because it had the best val macro-F1.
We also scored kNN and the MLP, so we can compare them.
Each model is the same model that we scored on val (the val scores repeat exactly).

| Model | Val macro-F1 | **Test macro-F1** | Test accuracy | Chance (test) |
|---|---|---|---|---|
| **Logistic Regression** | 0.507 | **0.523** | 0.543 | 0.249 |
| kNN | 0.453 | 0.459 | 0.524 | 0.251 |
| MLP | 0.487 | 0.502 | **0.571** | 0.244 |

Test F1 and recall for each family (Logistic Regression):

| Family | Test perfumes | F1 | Recall |
|---|---|---|---|
| fresh | 980 | 0.62 | 0.62 |
| floral | 801 | 0.58 | 0.60 |
| oriental | 931 | 0.50 | 0.43 |
| woody | 350 | 0.41 | 0.51 |

- The test scores are close to the val scores (0.006 to 0.016 higher). So the results generalize to new perfumes.
- The order of the models is the same as on val. LogReg is best on macro-F1, and the MLP on accuracy.
- Woody recall on test: LogReg 0.51, kNN 0.12, MLP 0.14. The class imbalance result repeats.
- **Final result: Logistic Regression, test macro-F1 0.52. Chance is 0.25.**

---

## 6. Discussion and limitations

- **The target is the main limit.** Most perfumes are blends. A single label loses information.
  A multi-label target fits blends better (section 4.10), but the gain over chance stays the same.
- **Cleaning is not the limit.** The notes are already standard.
  The best cleaning and feature ideas gain only 0.01.
- **The accord-to-family mapping is our own.** We used the Edwards wheel as a guide.
  Another mapping can give different results.
- **Notes are only part of the smell.** The amount of each note is not in the data.
  Two perfumes with the same notes can smell different.
- **Rare notes.** 60% of the 3,609 note names occur fewer than 5 times.

---

## 7. Conclusion

All three models predict the Edwards family about twice as well as chance.
Logistic Regression with balanced class weights is the best on macro-F1 (0.51 vs. 0.25 for chance).
The MLP has the best accuracy, but it finds few woody perfumes.
The learned notes match the Edwards wheel. So the notes contain real information about the family.

All models stop at the same score.
More complexity, more data, and better cleaning each help by 0.01 or less.
The reason is the target: most perfumes are blends, but each one gets only one family.
When the second family also counts, macro-F1 increases to 0.81.
A multi-label target describes blends better (macro-F1 0.69).
But its gain over chance is the same as single-label.
So the notes hold a fixed amount of information about the family, and all our models find about that amount.
