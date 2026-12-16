# Predicting Fragrance Families from Notes

SYS 411 final project.

A perfume has top notes, middle notes and base notes.
This project predicts the family of a perfume from its notes alone.
The four families come from the Michael Edwards fragrance wheel: **floral, fresh, oriental and woody**.

I compare three machine learning models from scikit-learn:
Logistic Regression, k-Nearest Neighbors (kNN) and a small neural network (MLP).
A linear SVM is an extra check.

## Research questions

1. How do Logistic Regression, kNN and the MLP compare?
2. Which note stage (top, middle or base) predicts the family best?
3. How do the dataset size and the model complexity change the score?

## Main results (test set, used one time at the end)

| Model               | Accuracy | Macro-F1 |
|---------------------|----------|----------|
| Logistic Regression | 83.1%    | 0.788    |
| kNN                 | 74.5%    | 0.671    |
| MLP                 | 83.8%    | 0.794    |
| Linear SVM (extra)  | 83.5%    | 0.798    |

A random guess gets a macro-F1 of about 0.24.

- **Question 1:** Logistic Regression and the MLP are almost the same. kNN is clearly the weakest.
- **Question 2:** middle notes are the best single stage. Base notes are the weakest.
  All three stages together are the best.
- **Question 3:** more training data still helps. A more complex model only fits the training data better.
  It does not score better on new perfumes.

The full report is `docs/report.md`.

## Data

**Parfumo.** The main data is the Parfumo dataset from TidyTuesday (10 December 2024, 59,325 perfumes).
`scripts/get_data.sh` downloads it into `data/raw/`.

**The target.** The data has no family column.
I make the family from the "Main_Accords" column with the mapping in `src/data/family_map.py`.
The accords are only used to make the target. They are never a feature.

**Pure perfumes.** Most perfumes are blends of two families. A blend has no single correct family.
So I keep only the "pure" perfumes: the first two accords are in the same family.

**Fragrantica.** Parfumo gives only 3,973 pure perfumes.
So I add 13,885 pure perfumes from the Kaggle dataset "Fragrantica Perfumes" by Le Decanteur
(https://www.kaggle.com/datasets/ledecanteur/fragrantica-perfumes, license CC BY-NC-SA 4.0).
The file `data/external/fragrantica_pure.csv` was made with the same family mapping and the same rules.
Perfumes that Parfumo already has were removed from it.

After all cleaning steps: **17,858 pure perfumes**
(fresh 7,330, oriental 5,721, floral 3,419, woody 1,388).
The split is 70% train, 15% validation and 15% test.

## Project layout

```
.
├── main.py                 # Runs the whole project from start to end
├── predict.py              # Try the models on your own notes
├── requirements.txt        # Python packages and versions
├── environment.yml         # The same packages as a conda environment
├── data/                   # Not in git (made by the scripts)
│   ├── raw/                # parfumo_data_clean.csv (scripts/get_data.sh)
│   ├── external/           # fragrantica_pure.csv
│   └── processed/          # Made by main.py
├── docs/
│   ├── proposal.pdf
│   └── report.md           # Final report
├── notebooks/
│   └── 01_eda.ipynb        # First look at the raw data
├── reports/                # Scores (JSON / CSV)
│   └── figures/            # Charts made by main.py
├── scripts/
│   └── get_data.sh         # Downloads the raw data
├── src/
│   ├── data/               # Load, clean, family target, pure filter, split
│   ├── features/           # Notes -> 0/1 columns
│   ├── models/             # The models, tuning and the experiments
│   ├── utils/              # Save JSON
│   └── visualization/      # Charts
└── tests/                  # Quick tests for cleaning, features and the split
```

## How to run

```bash
conda env create -f environment.yml
conda activate fragrance-ml
bash scripts/get_data.sh
# Put fragrantica_pure.csv in data/external/
python main.py
python -m unittest discover -s tests
```

`main.py` takes about 5 minutes. It writes the clean data to `data/processed/`,
the scores to `reports/` and the charts to `reports/figures/`.
SEED = 42 everywhere, so every run gives the same numbers.

## Try the models on one perfume

Run `main.py` first. Then:

```bash
python predict.py
```

The script trains the three models with their best settings (about 10 seconds).
It shows one example perfume per family from the validation set. Then it asks you for notes:

```
  top notes:    bergamot, lemon
  middle notes: lavender
  base notes:   musk, cedarwood

Your perfume
  logreg  predicts fresh
  knn     predicts fresh
  mlp     predicts fresh
```

Separate the notes with commas. Upper case and extra spaces do not matter.
If a note is not in the training data (for example a typo), the script tells you and ignores it.
Press Enter three times to stop. The script never uses the test set.
