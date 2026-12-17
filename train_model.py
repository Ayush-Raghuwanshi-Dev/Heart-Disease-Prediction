from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feature_options import TARGET_LABELS


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "heart.csv"
MODEL_PATH = ROOT / "heart_knn_model.pkl"
FEATURE_COLUMNS = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
)
TARGET_COLUMN = "target"
N_NEIGHBORS = 7


def load_training_data(data_path=DATA_PATH):
    data = pd.read_csv(data_path)
    required_columns = set(FEATURE_COLUMNS) | {TARGET_COLUMN}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "Training data is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if data[list(required_columns)].isnull().any().any():
        raise ValueError("Training data contains missing values.")

    features = data.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise")
    target = pd.to_numeric(data[TARGET_COLUMN], errors="raise")
    if set(target.unique()) != {0, 1}:
        raise ValueError("The target column must contain both binary labels 0 and 1.")
    return features, target


def create_model():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=N_NEIGHBORS)),
        ]
    )


def train_and_save(data_path=DATA_PATH, artifact_path=MODEL_PATH):
    features, target = load_training_data(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.33,
        random_state=42,
    )

    evaluation_model = create_model()
    evaluation_model.fit(x_train, y_train)
    test_accuracy = accuracy_score(y_test, evaluation_model.predict(x_test))

    model = create_model()
    model.fit(features, target)
    artifact = {
        "model": model,
        "feature_columns": list(FEATURE_COLUMNS),
        "target_labels": TARGET_LABELS,
        "n_neighbors": N_NEIGHBORS,
        "training_rows": len(features),
        "holdout_accuracy": float(test_accuracy),
        "sklearn_version": __import__("sklearn").__version__,
    }

    artifact_path = Path(artifact_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)
    return artifact


if __name__ == "__main__":
    trained_artifact = train_and_save()
    print(f"Saved model: {MODEL_PATH}")
    print(f"Training rows: {trained_artifact['training_rows']}")
    print(f"Neighbors: {trained_artifact['n_neighbors']}")
    print(f"Holdout accuracy: {trained_artifact['holdout_accuracy']:.2%}")
    print(f"scikit-learn: {trained_artifact['sklearn_version']}")
