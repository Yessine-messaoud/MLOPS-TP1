from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

def train_and_save_model(save_path: str | Path = None, test_size: float = 0.2, random_state: int = 42):
    """
    Charge Iris, entraîne un RandomForest, affiche la précision sur le test et sauvegarde le modèle.
    """
    data = load_iris()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(random_state=random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy on test set: {acc:.4f}")

    if save_path is None:
        save_path = Path(__file__).parent / "iris_model.joblib"
    else:
        save_path = Path(save_path)

    joblib.dump(model, save_path)
    print(f"Model saved to: {save_path}")

    return model, acc

if __name__ == "__main__":
    train_and_save_model()