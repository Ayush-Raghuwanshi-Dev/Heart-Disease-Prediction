FEATURE_OPTIONS = {
    "sex": {
        "Female": 0,
        "Male": 1,
    },
    "cp": {
        "Typical chest discomfort": 0,
        "Atypical chest discomfort": 1,
        "Non-anginal chest pain": 2,
        "No chest pain reported": 3,
    },
    "fbs": {
        "No — 120 mg/dL or below": 0,
        "Yes — above 120 mg/dL": 1,
    },
    "restecg": {
        "Normal": 0,
        "ST/T-wave changes": 1,
        "Possible enlargement of a heart chamber": 2,
    },
    "exang": {
        "No": 0,
        "Yes": 1,
    },
    "slope": {
        "Rises": 0,
        "Stays flat": 1,
        "Falls": 2,
    },
    "ca": {
        "No major vessels seen": 0,
        "1 major vessel seen": 1,
        "2 major vessels seen": 2,
        "3 major vessels seen": 3,
        "Unclear entry in the source data": 4,
    },
    "thal": {
        "Not specified in the source data": 0,
        "Normal result": 1,
        "Fixed finding": 2,
        "Reversible finding": 3,
    },
}

FEATURE_DISPLAY_NAMES = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest pain description",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Cholesterol (mg/dL)",
    "fbs": "Fasting blood sugar",
    "restecg": "Resting ECG result",
    "thalach": "Peak exercise heart rate",
    "exang": "Chest discomfort during exercise",
    "oldpeak": "Exercise-related ST change",
    "slope": "ST-segment slope during exercise",
    "ca": "Major vessels seen in imaging",
    "thal": "Thalassemia test category",
}

TARGET_LABELS = {
    0: "No heart disease recorded",
    1: "Heart disease recorded",
}


def make_readable_dataset(data):
    required_columns = set(FEATURE_DISPLAY_NAMES) | {"target"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing columns needed for display: "
            + ", ".join(sorted(missing_columns))
        )

    readable = data.copy()
    for column, choices in FEATURE_OPTIONS.items():
        code_to_label = {code: label for label, code in choices.items()}
        labels = readable[column].map(code_to_label)
        if labels.isna().any():
            raise ValueError(
                f"Dataset contains an unknown category in '{column}'."
            )
        readable[column] = labels

    target_labels = readable["target"].map(TARGET_LABELS)
    if target_labels.isna().any():
        raise ValueError("Dataset contains an unknown target label.")
    readable["target"] = target_labels

    return readable.rename(
        columns={**FEATURE_DISPLAY_NAMES, "target": "Source label"}
    )
