# Presentation guide: understand and defend the project

Read this before the final presentation. It explains the project in plain words.
The full details and numbers are in `report_draft.md`.

---

## 1. The whole project in 6 sentences

1. I want to predict a perfume's family (floral, fresh, oriental, woody) from its notes.
2. The dataset has no family column, so I built one from the perfume's "main accords".
3. I compared three models: Logistic Regression, kNN, and a neural network (MLP).
4. Logistic Regression is the best: test macro-F1 0.52, where a random guess gets 0.25.
5. The score stops there because most perfumes are blends of two families, but I give each perfume one label.
6. When the second family also counts as correct, the score goes to 0.81. So the models learn real patterns.

If you remember only one idea: **the models work. The limit is that a blend has no single correct answer.**

---

## 2. What the numbers mean

### Macro-F1 (the main score)

- For each family, F1 asks: "When the model says woody, is it right? And does it find the woody perfumes?"
- Macro-F1 is the average of the four family scores. Each family counts the same.
- Why not accuracy? A model that never says "woody" can still get good accuracy, because woody is small (11%).
  Macro-F1 punishes that. So macro-F1 is fair to small families.

### Precision and recall (for one family, e.g. woody)

- **Recall** = of all real woody perfumes, how many did the model find? (LogReg: 44%)
- **Precision** = of all perfumes the model called woody, how many are really woody? (LogReg: 28%)

### Chance (the baseline)

- A score means nothing alone. "0.51" is only good or bad next to a baseline.
- Random guessing (with the family sizes) gets macro-F1 0.25.
- So the model is about **twice as good as guessing**. The honest measure is the **gain over chance** (+0.26).

### CV, validation, test

- **CV (cross-validation)**: inside the training data, I split into 5 parts. Train on 4, test on 1, five times.
  I use it to choose settings (like C for LogReg).
- **Validation**: a separate 15% that I use to compare the three models.
- **Test**: a separate 15% that I use **one time** at the end. This is the honest final score.
- Why three sets? If I choose settings using the test set, the test score is no longer honest.

### Train error vs. validation error

- **Underfitting**: both errors high and close together. The model is too simple.
- **Overfitting**: train error low, validation error high. The model memorizes.
- My result: making the models more complex lowers train error, but validation error stays at the same level.
  So the problem is not the model. It is the information in the data and the target.

---

## 3. My decisions and why (be ready to explain each one)

| Decision | Why |
|---|---|
| Build the family from the first accord | The dataset has no family column. The strongest accord is the main character of the perfume. |
| Never use accords as features | The accords make the answer. Using them would be cheating (data leakage). |
| Four Michael Edwards families | It is the standard published fragrance wheel. Every perfume fits it. My six-family split was my own invention and hard to justify. |
| One 0/1 column per note per stage | Simple and clear. `top_rose` and `base_rose` stay different, so I can test which stage matters. |
| Copies of a perfume stay in one set | If an EDT is in train and its EDP is in test, the test is too easy. |
| Macro-F1 as the main score | It is fair to small families like woody. |
| No scaling of features | All features are already 0 or 1. Scaling would make rare notes count too much. |
| Balanced class weights for LogReg | Without it, the model ignores woody. With it, woody recall goes from about 0.12 to 0.44. |
| No class weights for kNN and the MLP | To show the effect of class imbalance (research question 3). |
| Kept perfumes with conflicting labels | Removing them changed the score by only 0.001. |
| Did not do more cleaning | I measured it: the best cleaning ideas gain only 0.01. The notes are already standard names. |
| Multinomial LogReg for one family | The probabilities add up to 1, so it picks one family. |
| One-vs-rest LogReg for multi-label | Four separate yes/no models, so a perfume can be woody AND oriental. |

---

## 4. Questions your professor may ask

**"Your accuracy is only 53%. Isn't that bad?"**
There are four families, so a random guess gets 28% accuracy and 0.25 macro-F1. My model doubles that.
Also, 61% of my wrong answers are the perfume's second family. For a woody-oriental blend, "oriental" is not really wrong.
When the second family counts, macro-F1 is 0.81.

**"Why didn't you use a stronger model?"**
I tried three very different models, and all stop at the same level.
More complexity only lowered the train error, not the validation error.
So a stronger model would memorize more, not predict better. The limit is the single-label target.

**"How do you know you are not overfitting?"**
Validation scores are within 0.015 of the CV scores. The test set was used only once, at the end.
The test score (0.52) is close to the validation score (0.51). So the model works on new perfumes.
I also checked train vs. validation error for each setting (C, k, network size, epochs).

**"How do you know there is no leakage?"**
The accords make the target, so they are never features.
The note list is learned from the training data only.
Copies of a perfume and perfumes with identical notes are always in the same set.

**"Why is woody the hardest family?"**
It is the smallest (11%). It also shares notes like oud and patchouli with oriental.
203 oriental perfumes get the answer "woody", and many woody perfumes get "oriental".

**"Why does Logistic Regression win on macro-F1 but the MLP on accuracy?"**
LogReg uses balanced class weights. It finds more woody perfumes (44% vs. 12%),
but it makes more mistakes on the big families. Macro-F1 rewards the first. Accuracy rewards the second.

**"Why four families and not six?"**
The Edwards wheel is the standard. Scores are 0.10 higher with four,
but chance is also higher, so the gain over chance is the same. I did not choose four to get a better number.

**"Did the multi-label target help?"**
It describes blends better: macro-F1 0.69. But chance is also higher, and the gain over chance stays about +0.26.
So it is a better description of the data, not a better model.

**"Which note stage matters most?"** (research question 2)
Middle notes, for all three models (LogReg 0.45 alone). Base notes are the weakest (0.39).
Musk, sandalwood, vanilla, and amber are base notes in 26-41% of all perfumes, in every family.
So they do not separate the families. Each extra stage still helps: all three together are best (0.52).

**"Does more data help?"** (research question 3)
A little. LogReg goes from 0.45 (10% of the data) to 0.52 (100%), but the last 25% adds only 0.01.

**"What would you do with more time?"
Collect a cleaner label, for example expert-chosen families instead of accords.
Use the amount of each note, which this dataset does not have.

---

## 5. Words to use (and to avoid)

| Say | Do not say |
|---|---|
| "twice as good as chance" | "only 51%, so it failed" |
| "the target is the limit" | "the model is bad" |
| "the gain over chance is the same" | "four families improved the model" |
| "the models learn real notes: vanilla → oriental, rose → floral" | "it is a black box" |
| "I measured it" | "I think" |
