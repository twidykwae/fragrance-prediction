import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

SEED = 42

# Early stopping can end training before the "converged" check. That is expected.
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def build_mlp_model() -> tuple:
    """Return a small neural network (MLP) and the settings to try in CV.

    early_stopping keeps 10% of the training rows aside and stops when their score stops rising.
    MLPClassifier has no class weights.
    """
    model = MLPClassifier(early_stopping=True, max_iter=200, random_state=SEED)
    param_grid = {
        "notes__min_df": [1, 5, 20],
        # (64,) = one hidden layer of 64 units. A bigger network can learn more, but can also overfit.
        "model__hidden_layer_sizes": [(64,), (128,)],
        # alpha is the regularization. A bigger alpha keeps the weights small.
        "model__alpha": [0.001, 0.01, 0.1],
    }
    return model, param_grid
