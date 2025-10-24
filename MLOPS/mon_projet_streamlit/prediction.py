from pathlib import Path
import joblib
import numpy as np
from typing import Union, Any

def load_model(save_path: Union[str, Path, None] = None) -> Any:
    """
    Charge un modèle sauvegardé (joblib). Par défaut cherche "iris_model.joblib" dans le répertoire courant.
    """
    if save_path is None:
        save_path = Path(__file__).parent / "iris_model.joblib"
    else:
        save_path = Path(save_path)
    return joblib.load(save_path)

def predict(model: Any, X, return_proba: bool = False):
    """
    Prédit les classes pour X avec le modèle fourni.
    - X peut être une liste/array pour un ou plusieurs échantillons (shape (n_features,) ou (n_samples, n_features)).
    - return_proba: retourne aussi les probabilités si le modèle implémente predict_proba.
    Retourne un dict: {"predictions": [...], "probabilities": [...]} (probabilities optionnel).
    """
    X_arr = np.asarray(X)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    preds = model.predict(X_arr).tolist()
    result = {"predictions": preds}

    if return_proba and hasattr(model, "predict_proba"):
        result["probabilities"] = model.predict_proba(X_arr).tolist()

    return result

def predict_from_path(X, save_path: Union[str, Path, None] = None, return_proba: bool = False):
    """
    Charge le modèle depuis save_path puis prédit sur X.
    """
    model = load_model(save_path)
    return predict(model, X, return_proba=return_proba)

if __name__ == "__main__":
    # petit exemple d'utilisation avec le jeu Iris (nécessite que iris_model.joblib existe)
    from sklearn.datasets import load_iris
    data = load_iris()
    sample = data.data[:2]  # deux premiers échantillons
    model = load_model()
    print(predict(model, sample, return_proba=True))