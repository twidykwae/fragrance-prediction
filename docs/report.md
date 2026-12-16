# Predicting Fragrance Families from Notes

**SYS 411 Final Project Report**

Twidy Kwae

December 2026

## Abstract

In this project, I predict the fragrance family of a perfume from its notes only.
I use the four families of the Michael Edwards fragrance wheel: floral, fresh, oriental and woody.
The data has 17,858 "pure" perfumes from two websites, Parfumo and Fragrantica.
Each note in each stage becomes one 0/1 feature.
I compare three models: Logistic Regression, k-Nearest Neighbors (kNN) and a small neural network (MLP).
I tune each model with 5-fold cross-validation, and I use the test set only one time, at the end.
Logistic Regression and the MLP are almost equal, with 83.1% and 83.8% test accuracy (macro-F1 0.79).
kNN is the weakest model, with 74.5%. A random guess gets about 31%.
Middle notes give the most information, and base notes give the least.
More training data helps every model, but a more complex model does not.

## 1. Introduction

### 1.1 Background

A perfume has notes in three stages:

- **Top notes** are the first smell. They go away after a few minutes. Example: bergamot.
- **Middle notes** come next. They are the "heart" of the perfume. Example: rose.
- **Base notes** stay for many hours. Example: musk.

A fragrance family is a group of perfumes that smell alike.
The Michael Edwards fragrance wheel [3] is a standard system for these families.
It has four main families:

Table: The four main families of the Michael Edwards wheel

| Family | Typical notes |
|---|---|
| Floral | rose, jasmine, iris |
| Fresh | citrus, sea notes, green notes |
| Oriental (also called "amber") | vanilla, spices, resins |
| Woody | cedar, sandalwood, oud, leather |

### 1.2 Motivation

I am interested in colognes. I want to know how a scent changes from the first spray to the dry-down.
I also pitched a cologne brand with a partner at Trojan Arena.
In an earlier data science project, I studied the chemistry of sweet and gourmand scents.

### 1.3 The problem

This task is not easy, for two reasons:

1. **Similar notes, different family.** Two perfumes can share most of their notes but be in different families.
   One different note can change the family.
2. **One perfume, more than one family.** Many perfumes are blends, for example 45% woody and 35% oriental.
   But the model must give one family only.

### 1.4 Research questions

1. **Which model works best?** I compare Logistic Regression, kNN and an MLP.
2. **Which note stage gives the most information?** Top, middle or base notes.
3. **What limits the score?** I look at the dataset size and the model complexity.

### 1.5 Hypothesis

I expected the MLP to perform best, for two reasons:

- The MLP is the most complex of the three models. It can fit more complicated patterns.
- Its hidden layer can learn patterns of notes that occur together.
  For example, oud together with saffron can mean oriental.

## 2. Data

### 2.1 Sources

**Parfumo.** The main data is the Parfumo dataset from TidyTuesday (10 December 2024) [1].
It has 59,325 perfumes and 12 columns.
The important columns are Top_Notes, Middle_Notes, Base_Notes and Main_Accords.
Parfumo users vote for the "main accords" of a perfume, for example "Woody, Spicy, Amber".

**Fragrantica.** Parfumo gave too few clear perfumes (see section 2.4).
Thus, I added perfumes from a second website, Fragrantica.
The file comes from the Kaggle dataset "Fragrantica Perfumes" by Le Decanteur (license CC BY-NC-SA 4.0) [2].
I used the same family mapping and the same rules for this data.
I removed every Fragrantica perfume that Parfumo already has. Thus, no perfume occurs two times.

### 2.2 The target: the family

The data has no family column. Thus, I made one from the main accords.
The file `src/data/family_map.py` gives each accord a family. Some examples:

- Citrus, Aquatic and Fresh → fresh
- Sweet, Spicy and Resinous → oriental
- Leathery, Smoky and Earthy → woody
- Floral and Powdery → floral

The first accord is the strongest one. Thus, the first accord with a family gives the family.

**Leakage rule.** The accords make the answer. Thus, I never use the accords as an input to the model.
The model sees the notes only.

### 2.3 Cleaning

I cleaned the Parfumo data in these steps:

Table: Cleaning steps for the Parfumo data

| Step | Perfumes removed | Perfumes left |
|---|---|---|
| Raw data | | 59,325 |
| Repeated header rows | 10 | |
| Duplicate web addresses | 35 | |
| No notes | 28,128 | |
| No family (no accords) | 9,895 | |
| Same perfume and same notes (merged) | 734 | |
| **Clean Parfumo perfumes** | | **20,523** |

I also cleaned the note names.
I changed them to lower case. I removed extra spaces and the symbols ® and ™.
I merged only exact spelling variants, for example "cedar" and "cedarwood".
I did not merge names that only contain the same word. For example, "rose" and "rosemary" are different materials.

### 2.4 Pure perfumes

Most perfumes are blends of two families. A blend has no single correct family.
Thus, I kept only the "pure" perfumes.
A perfume is pure when its first two accords are in the same family.

- "Citrus, Aquatic, Woody" is pure fresh, because citrus and aquatic are both fresh.
- "Woody, Sweet" is a blend of woody and oriental. I removed it.

I added the 14,042 Fragrantica perfumes to the 20,523 Parfumo perfumes (34,565 in total).
Then I applied these filters:

Table: Filters that keep only the pure perfumes

| Step | Perfumes removed | Reason |
|---|---|---|
| Blends | 13,941 | No single correct family |
| Fewer than 10 ratings | 2,252 | Few votes, so the accords are not reliable |
| Not all three note stages | 9 | Question 2 needs all three stages |
| Fewer than 4 notes | 86 | Too little input |
| Same notes, different family | 178 | The labels contradict each other |
| Versions of one perfume with different families | 16 | The labels contradict each other |
| Extra versions of one perfume | 126 | One perfume must count one time only |
| Same notes as another perfume | 99 | A copy must not be in train and in test |
| **Pure perfumes** | | **17,858** |

13,885 of the pure perfumes come from Fragrantica and 3,973 come from Parfumo.

### 2.5 Exploratory data analysis (EDA)

**The families are not balanced.**

Table: Perfumes per family

| Family | Perfumes | Share |
|---|---|---|
| Fresh | 7,330 | 41% |
| Oriental | 5,721 | 32% |
| Floral | 3,419 | 19% |
| Woody | 1,388 | 8% |

![Perfumes per family](../reports/figures/eda_family_counts.png)

Woody is only 8% of the data. A model can ignore woody and still get a high accuracy.
That is why I also report macro-F1 (section 3.5).

**There are many notes, and most of them are rare.**

- The perfumes use 2,929 different notes.
- A typical perfume has 9 notes.
- 1,771 notes occur in fewer than 5 perfumes. A model can easily memorize a rare note.

**A few notes occur in many perfumes.**
Musk is in 44% of the perfumes. Bergamot is in 34%, vanilla in 33% and amber in 31%.

![The most common notes](../reports/figures/eda_top_notes.png)

## 3. Method

### 3.1 Steps

1. **Clean.** Remove empty rows, repeated rows and unclear labels (section 2).
2. **Split.** 70% train, 15% validation, 15% test.
3. **Encode.** Turn the notes of each perfume into 0s and 1s.
4. **Train and tune.** Train the three models. Choose their settings with 5-fold cross-validation.
5. **Test.** Score each model one time on the test set.

`python main.py` does all these steps. SEED = 42 everywhere, so each run gives the same numbers.

### 3.2 Split

Table: The train, validation and test split

| Set | Perfumes | Use |
|---|---|---|
| Train | 12,500 (70%) | Train the models and tune them with cross-validation |
| Validation | 2,679 (15%) | Compare the models during the work |
| Test | 2,679 (15%) | One final score at the end |

Each set has the same family shares as the full data (a "stratified" split).
Each perfume and each note list occurs only one time. Thus, no copy can be in train and in test.

### 3.3 Features: multi-hot encoding

Each note in each stage becomes one column. The value is 1 if the perfume has that note, and 0 if not.
A perfume has many notes, so it has many 1s. That is why the name is "multi-hot".

Example: a perfume with top bergamot and lemon, middle rose and base musk.

Table: Multi-hot encoding of one example perfume

| top_bergamot | top_lemon | mid_rose | base_musk | base_rose | base_vanilla | ... |
|---|---|---|---|---|---|---|
| 1 | 1 | 1 | 1 | 0 | 0 | ... |

- **The stages stay apart.** Rose as a top note and rose as a base note are two different columns.
  Thus, I can test each stage alone (question 2).
- **The note list comes from the training data only.** Thus, no information from the test set gets into the model.
- I do not scale the features, because each value is already 0 or 1.

### 3.4 Models

I use the scikit-learn library [4] for all models.

**k-Nearest Neighbors (kNN).**
kNN finds the k training perfumes with the most similar note lists. These perfumes vote on the family.
Assumption: perfumes with similar notes share a family.

**Logistic Regression.**
Each note adds or removes points for each family. The family with the highest total wins.
Assumption: a family is a weighted sum of notes.

**MLP (multi-layer perceptron).**
The MLP is a small neural network. Its hidden layer can learn that two notes together have a new meaning.
Assumption: combinations of notes are important, not only single notes.

### 3.5 Tuning

Overfitting means that a model memorizes the training perfumes and does not learn general patterns.
There are many rare notes, so overfitting is easy here.
Thus, each model has a setting that keeps it simple, and I tuned it.

**5-fold cross-validation.** I split the training data into 5 parts.
The model trains on 4 parts and is scored on the 5th part. This repeats 5 times.
The setting with the best mean score wins. Then the winner trains again on all of the training data.
The test set is not used for tuning.

Table: Settings tried in 5-fold cross-validation, and the best setting

| Model | Settings I tried | Best setting |
|---|---|---|
| kNN | k from 5 to 81; vote weights uniform or distance; rare-note limit 1 to 20 | k = 11, distance weights |
| Logistic Regression | C from 0.01 to 10; class weights none or balanced; rare-note limit 1 to 20 | C = 1, no class weights |
| MLP | 64 or 128 hidden units; alpha (weight decay) 0.001 to 0.1; rare-note limit 1 to 20 | 64 units, alpha = 0.001 |

Notes on the settings:

- **kNN distance.** I tried three ways to measure "similar": cosine, Jaccard and Euclidean.
  Cosine and Jaccard gave almost the same score. Euclidean was clearly the worst.
  Euclidean distance on 0/1 data counts the notes that two perfumes do not share.
  Thus, two perfumes with long note lists look far apart, even when they share many notes.
  Cosine compares the share of notes in common, so it is fair to short and long note lists. I kept cosine.
- **kNN vote weights.** With "uniform" weights, each neighbor gets the same vote.
  With "distance" weights, closer perfumes get a bigger vote. Distance weights won.
- **Logistic Regression C.** C sets how much the model can trust single notes. A smaller C gives a simpler model.
- **MLP.** The MLP uses early stopping: training stops when the score on held-out data stops going up.
  It uses the Adam optimizer and a batch size of 200.

### 3.6 Metrics

- **Accuracy** is the percentage of perfumes with the correct family.
- **F1** is a score for one family. It combines two things:
  - Precision: of the perfumes that the model calls woody, how many are woody?
  - Recall: of the real woody perfumes, how many does the model find?
- **Macro-F1** is the average F1 of the four families. Each family counts the same.
  Thus, the small woody family counts as much as the big fresh family.

Accuracy alone can look too good here. A model that always says "fresh" already gets 41% accuracy.
Its macro-F1 is only 0.15. A random guess gets about 31% accuracy and a macro-F1 of about 0.24.

## 4. Results

### 4.1 Question 1: which model works best?

Table: Train and test results for each model

| Model | Train accuracy | Test accuracy | Train macro-F1 | Test macro-F1 |
|---|---|---|---|---|
| Logistic Regression | 91.2% | 83.1% | 0.887 | 0.788 |
| **MLP** | 90.9% | **83.8%** | 0.884 | **0.794** |
| kNN | 99.9% | 74.5% | 0.999 | 0.671 |
| Random guess | | about 31% | | about 0.24 |

![Model comparison on the test set (svm is the extra model in Appendix B)](../reports/figures/test_model_comparison.png)

- **The MLP and Logistic Regression are almost equal.** The MLP is less than one point higher.
- **kNN is clearly the weakest model.** It is about 9 points lower in accuracy.
- All three models are much better than a random guess.
- For Logistic Regression and the MLP, the gap between train and test is 7 to 8 points.
  This is a small amount of overfitting. The models learned general patterns.
- **Why kNN gets almost 100% on train.** kNN uses distance weights.
  When I score a training perfume, the perfume is in its own neighbor list, at distance 0.
  Its vote weight is 1 ÷ 0, which is infinite. Thus, it always votes for its own family.
  The kNN train score does not show real performance. Only the test score is important.

The validation scores agree with the test scores. On validation, Logistic Regression gets 83.4% (macro-F1 0.780),
the MLP gets 83.9% (0.786) and kNN gets 75.4% (0.678).

Table: Test F1 for each family

| Family | Test perfumes | Logistic Regression | kNN | MLP |
|---|---|---|---|---|
| Fresh | 1,100 | 0.89 | 0.81 | 0.89 |
| Oriental | 858 | 0.83 | 0.76 | 0.84 |
| Floral | 513 | 0.77 | 0.66 | 0.77 |
| Woody | 208 | 0.66 | 0.45 | 0.67 |

- Fresh is the easiest family. It is also the biggest family.
- Woody is the hardest family. It is the smallest family.
- kNN finds only 32% of the woody perfumes. Logistic Regression and the MLP find 61%.
  In a kNN vote, the big families win more often.
- Woody perfumes often get the answer "oriental" or "fresh".
  Woody and oriental share notes such as oud, patchouli and incense.

**My hypothesis.** I expected the MLP to perform best. It did score highest, but only by less than one point.
Thus, the extra complexity of the MLP did not help much. A simple linear model is almost as good.

### 4.2 Question 2: which note stage gives the most information?

I trained each model again with the notes of one stage only, and then with pairs of stages.
Each model kept its best settings. The score is the macro-F1 from 5-fold cross-validation in the training data.

Table: Macro-F1 for each set of note stages (5-fold cross-validation)

| Notes used | Logistic Regression | kNN | MLP |
|---|---|---|---|
| Top only | 0.569 | 0.519 | 0.548 |
| **Middle only** | **0.622** | **0.578** | **0.623** |
| Base only | 0.510 | 0.455 | 0.499 |
| Top + middle | 0.718 | 0.634 | 0.710 |
| Top + base | 0.681 | 0.582 | 0.672 |
| Middle + base | 0.715 | 0.614 | 0.714 |
| All three | 0.785 | 0.664 | 0.784 |

![Note stage results (svm is the extra model in Appendix B)](../reports/figures/stages_pure.png)

- **Middle notes are the best single stage** for all three models.
- **Base notes are the weakest single stage** for all three models.
- The order is the same for every model. Thus, the result does not depend on the model.
- Each extra stage helps. All three stages together give the best score.

A possible reason:

- Middle notes are the heart of the perfume. Rose, jasmine and iris are middle notes, and they point to one family.
- Base notes such as musk, vanilla and amber occur in almost all families.
  A note that is in every family does not help to separate the families.

### 4.3 Question 3a: dataset size

I trained each model on 1,000, 2,500, 5,000, 7,500 and 10,000 perfumes.
Each time, I measured the score on the training perfumes and on held-out perfumes (5-fold cross-validation).

Table: Validation macro-F1 for each training size (5-fold cross-validation)

| Training perfumes | Logistic Regression | kNN | MLP |
|---|---|---|---|
| 1,000 | 0.674 | 0.559 | 0.673 |
| 2,500 | 0.728 | 0.606 | 0.709 |
| 5,000 | 0.756 | 0.628 | 0.762 |
| 7,500 | 0.775 | 0.654 | 0.779 |
| 10,000 | 0.785 | 0.660 | 0.786 |

![Learning curve for Logistic Regression](../reports/figures/learning_logreg_pure.png)

- **More data helps every model.** The validation score goes up at each step.
- The steps get smaller. The last 2,500 perfumes add about one point.
- **More data also decreases overfitting.** With 1,000 perfumes, Logistic Regression gets 97.5% accuracy on its training data,
  but only 75.7% on held-out data. With 10,000 perfumes, it gets 91.8% and 83.3%. The gap is much smaller.
- kNN gets about 100% on train at each size, because each training perfume is its own nearest neighbor.

### 4.4 Question 3b: model complexity

I made each model more flexible or less flexible.
Then I measured the train and validation accuracy with 5-fold cross-validation.
In each table, the model gets more flexible from top to bottom.

Table: Logistic Regression, different values of C

| Setting | Train | Validation |
|---|---|---|
| C = 0.01 | 76.8% | 75.5% |
| C = 0.1 | 85.2% | 81.4% |
| **C = 1 (chosen)** | 91.8% | **83.3%** |
| C = 10 | 95.2% | 81.6% |

Table: MLP, different network sizes

| Setting | Train | Validation |
|---|---|---|
| 16 units | 89.9% | 83.2% |
| **64 units (chosen)** | 91.3% | **83.3%** |
| 256 units | 91.3% | 82.5% |
| 2 layers, 64 + 64 units | 91.0% | 83.2% |

Table: kNN, different numbers of neighbors k

| Setting | Train | Validation |
|---|---|---|
| k = 81 | about 100% | 74.4% |
| k = 41 | about 100% | 74.8% |
| **k = 11 (chosen)** | about 100% | 74.2% |
| k = 1 | about 100% | 66.8% |

- **Logistic Regression.** A larger C increases the train accuracy from 76.8% to 95.2%.
  The validation accuracy stops at 83.3% (C = 1) and then decreases.
- **MLP.** The validation accuracy stays between 82.5% and 83.3% for all sizes.
  A bigger or deeper network does not help.
- **kNN.** With k = 1, only the single nearest perfume decides. The validation accuracy drops to 66.8%.
  The grid search chose k = 11 on macro-F1. On accuracy, k = 41 is a little higher, but the difference is less than one point.
- **Pattern:** a more flexible model scores higher on train, but not on validation. It only memorizes more.
  This is also why the simple Logistic Regression is equal to the neural network.

## 5. Discussion and limitations

- **The question is narrower.** The models only learn pure perfumes, with one clear family.
  A real shop also sells blends. The model cannot handle a blend well.
- **The family mapping is my own.** I used the Edwards wheel as a guide.
  Another mapping can give different families and different "pure" perfumes.
- **The accords come from user votes.** That is why I keep only perfumes with 10 or more ratings.
- **Woody is small.** Woody is only 8% of the data, and it is the hardest family for every model.
- **Notes are only part of the smell.** The data gives a list of notes, but not the amount of each note.
- **Two data sources.** Most pure perfumes come from Fragrantica. The two websites can describe notes in different ways.
  I matched the note names where both sites mean the same material.

## 6. Conclusion

The notes of a perfume can predict its Edwards family well when the family is clear.

- **Question 1:** Logistic Regression and the MLP tie at about 83% test accuracy (macro-F1 0.79).
  kNN is clearly the weakest model, with 75%.
- **Question 2:** middle notes give the most information. Base notes give the least,
  because notes such as musk and vanilla occur in every family.
- **Question 3:** more data helps every model. A more complex model only memorizes more.
- **Hypothesis:** the MLP did score highest, but only by less than one point over Logistic Regression.
  The extra complexity did not help much.

## 7. Future work

- **Stronger models.** Try gradient boosting (XGBoost, LightGBM, CatBoost) and random forests, fully tuned.
- **More perfumes.** The learning curves still go up. Woody perfumes are the most important.
- **Blends.** Predict a mix, for example "70% woody, 30% oriental", instead of one family. Then I can keep the blends.
- **Similar notes.** Teach the model which notes smell alike, for example from notes that occur together,
  or from chemistry data such as OpenPOM.
- **Note amounts.** Lab data (GC-MS) could show how much of each note a perfume has.
- **Release year.** Perfumes from different decades use different notes for the same family.
- **Applications.** Explain a prediction ("woody, because oud and patchouli beat bergamot"),
  or suggest notes for a target family.

## Appendix A: how to run the code

```
conda env create -f environment.yml
conda activate fragrance-ml
bash scripts/get_data.sh
python main.py
python -m unittest discover -s tests
python predict.py
```

`main.py` makes the cleaning, the split, the tuning, the note-stage results, the learning curves and the final test scores.
The train accuracies in section 4.1 and the complexity tables in section 4.4 come from an extra check with the same 5-fold cross-validation.
The test set was used one time only, at the end.

## Appendix B: extra model (linear SVM)

`main.py` also trains a linear Support Vector Machine (SVM) as an extra check.
It gets 83.5% test accuracy and a macro-F1 of 0.798. This is almost the same as Logistic Regression and the MLP.
It confirms that all good models stop at about the same score on this data.

## References

[1] TidyTuesday, "Parfumo Fragrance Dataset", 10 December 2024. https://github.com/rfordatascience/tidytuesday

[2] Le Decanteur, "Fragrantica Perfumes", Kaggle, CC BY-NC-SA 4.0. https://www.kaggle.com/datasets/ledecanteur/fragrantica-perfumes

[3] M. Edwards, "Fragrance Wheel", 1992–2016.

[4] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", Journal of Machine Learning Research, vol. 12, 2011.
