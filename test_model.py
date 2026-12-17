import joblib
import pandas as pd
import pytest

from feature_options import FEATURE_OPTIONS, make_readable_dataset
from train_model import FEATURE_COLUMNS, load_training_data, train_and_save


def test_artifact_round_trip_predicts_binary_targets(tmp_path):
    artifact_path = tmp_path / "heart-model.pkl"

    artifact = train_and_save(artifact_path=artifact_path)
    restored = joblib.load(artifact_path)
    features, _ = load_training_data()
    predictions = restored["model"].predict(features.iloc[:5])

    assert artifact["feature_columns"] == list(FEATURE_COLUMNS)
    assert restored["n_neighbors"] == 7
    assert len(predictions) == 5
    assert set(predictions).issubset({0, 1})
    assert 0 <= restored["holdout_accuracy"] <= 1


def test_training_rejects_missing_feature_column(tmp_path):
    data_path = tmp_path / "incomplete.csv"
    pd.DataFrame({"target": [0, 1]}).to_csv(data_path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_training_data(data_path)


def test_plain_language_choices_cover_every_source_category():
    features, _ = load_training_data()

    for column, choices in FEATURE_OPTIONS.items():
        assert set(choices.values()) == set(features[column].unique())
        assert len(choices.values()) == len(set(choices.values()))


def test_dataset_preview_uses_readable_category_and_target_labels():
    features, target = load_training_data()
    data = features.copy()
    data["target"] = target

    readable = make_readable_dataset(data)

    assert "Sex" in readable.columns
    assert "Source label" in readable.columns
    assert set(readable["Sex"]) == {"Female", "Male"}
    assert "Heart disease recorded" in set(readable["Source label"])
    assert "No heart disease recorded" in set(readable["Source label"])
