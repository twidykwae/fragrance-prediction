from sklearn.neighbors import KNeighborsClassifier


def build_knn_model() -> tuple:
    """Return a k-Nearest Neighbors model and the settings to try in CV.

    kNN finds the k train perfumes nearest to a perfume. They vote on the family.
    Cosine distance compares the share of notes in common. "brute" is the search method that supports it.
    """
    model = KNeighborsClassifier(metric="cosine", algorithm="brute")
    param_grid = {
        "notes__min_df": [1, 5, 10, 20],
        # Odd k values give fewer ties in the vote
        "model__n_neighbors": [5, 11, 21, 41, 81],
        # "distance": near neighbors get a bigger vote than far neighbors
        "model__weights": ["uniform", "distance"],
    }
    return model, param_grid
