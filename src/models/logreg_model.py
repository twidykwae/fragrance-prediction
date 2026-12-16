from sklearn.linear_model import LogisticRegression

SEED = 42


def build_logreg_model() -> tuple:
    """Return a Logistic Regression model and the settings to try in CV."""
    model = LogisticRegression(max_iter=3000, random_state=SEED)
    param_grid = {
        # Drop notes that fewer than this many train perfumes have
        "notes__min_df": [1, 5, 10, 20],
        # C is the opposite of regularization strength. Small C = simpler model.
        "model__C": [0.01, 0.1, 1, 10],
        # "balanced" gives small families more weight, so the model does not ignore them
        "model__class_weight": [None, "balanced"],
    }
    return model, param_grid
