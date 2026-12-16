from sklearn.svm import LinearSVC

SEED = 42


def build_svm_model() -> tuple:
    """Return a linear Support Vector Machine (SVM) and the settings to try in CV.

    A linear SVM draws the line between two families with the widest gap it can find.
    That works well for wide, sparse 0/1 data like the notes.
    It trains one line per family (one family against the rest).
    """
    model = LinearSVC(random_state=SEED)
    param_grid = {
        "notes__min_df": [1, 2, 5],
        # Small C = wider gap, simpler model
        "model__C": [0.01, 0.03, 0.1, 0.3, 1],
        "model__class_weight": [None, "balanced"],
    }
    return model, param_grid
