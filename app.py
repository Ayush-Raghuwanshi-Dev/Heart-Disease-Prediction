from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from feature_options import (
    FEATURE_DISPLAY_NAMES,
    FEATURE_OPTIONS,
    TARGET_LABELS,
    make_readable_dataset,
)


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "heart_knn_model.pkl"
DATA_PATH = ROOT / "heart.csv"

st.set_page_config(
    page_title="Heartwise | KNN explorer",
    page_icon="💙",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #eaf3f7;
        --muted: #9ab0bd;
        --teal: #65e0c2;
        --blue: #70a9ff;
        --panel: rgba(15, 33, 48, 0.82);
        --line: rgba(147, 184, 201, 0.16);
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(35, 122, 129, .20), transparent 34%),
            radial-gradient(ellipse at 90% 8%, rgba(62, 94, 161, .18), transparent 30%),
            #08131d;
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3, [data-testid="stMetricValue"] {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
    }
    [data-testid="stSidebar"] {
        background: #0c1b27;
        border-right: 1px solid var(--line);
    }
    [data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 18px 20px;
    }
    [data-testid="stMetricLabel"], .stCaption, .muted {
        color: var(--muted) !important;
    }
    [data-testid="stCaptionContainer"] p {
        color: #b6c8d2 !important;
    }
    div[data-testid="stForm"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 24px;
    }
    div[data-baseweb="tab-list"] {
        gap: 10px;
        border-bottom: 0;
    }
    div[data-baseweb="tab-list"] button[role="tab"] {
        color: #dce8ef;
        background: #10212f;
        border: 1px solid #294253;
        border-radius: 12px;
        padding: 10px 18px;
        transition: background .18s ease, border-color .18s ease, color .18s ease;
    }
    div[data-baseweb="tab-list"] button[role="tab"] p {
        color: inherit !important;
    }
    div[data-baseweb="tab-list"] button[role="tab"]:hover {
        color: #ffffff;
        background: #173144;
        border-color: #527387;
    }
    div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
        color: #65e0c2;
        background: #153342;
        border-color: #65e0c2;
    }
    div[data-baseweb="tab-highlight"],
    div[data-baseweb="tab-border"] {
        display: none;
    }
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    .stSelectbox label,
    .stSelectbox label p,
    .stNumberInput label,
    .stNumberInput label p {
        color: #eaf3f7 !important;
    }
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        color: #f3f8fb;
        background-color: #10212f;
        border-color: #365165;
    }
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] span,
    div[data-baseweb="input"] input {
        color: #f3f8fb !important;
        -webkit-text-fill-color: #f3f8fb;
    }
    div[data-baseweb="select"] svg {
        fill: #dce8ef;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] ul,
    div[data-baseweb="popover"] li {
        color: #f3f8fb;
        background-color: #10212f;
    }
    div[data-baseweb="popover"] li:hover,
    div[data-baseweb="popover"] li[aria-selected="true"] {
        color: #ffffff;
        background-color: #1b3d50;
    }
    .stNumberInput button {
        color: #eaf3f7 !important;
        background-color: #173144 !important;
        border-color: #365165 !important;
    }
    .hero {
        padding: 34px 38px;
        margin: 4px 0 26px;
        border-radius: 22px;
        border: 1px solid rgba(147, 184, 201, .19);
        background: linear-gradient(115deg, rgba(17, 47, 62, .96), rgba(17, 33, 57, .88));
        box-shadow: 0 22px 65px rgba(0, 0, 0, .20);
    }
    .eyebrow {
        color: var(--teal);
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .15em;
        text-transform: uppercase;
    }
    .hero h1 {
        font-size: clamp(2.1rem, 5vw, 3.6rem);
        line-height: 1.08;
        margin: 10px 0;
        letter-spacing: -.045em;
    }
    .hero p {
        color: #b6c8d2;
        max-width: 720px;
        font-size: 1.05rem;
        margin: 0;
    }
    .notice {
        padding: 14px 17px;
        margin: 14px 0 20px;
        border: 1px solid rgba(101, 224, 194, .24);
        border-radius: 12px;
        background: rgba(29, 86, 83, .20);
        color: #bed4d9;
        font-size: .9rem;
    }
    .prediction-result {
        padding: 22px 24px;
        margin: 18px 0 12px;
        border: 1px solid rgba(101, 224, 194, .34);
        border-radius: 16px;
        background: linear-gradient(115deg, rgba(20, 57, 66, .96), rgba(17, 39, 59, .96));
    }
    .prediction-result .result-eyebrow {
        color: #65e0c2;
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin: 0 0 8px;
    }
    .prediction-result h3 {
        color: #f3f8fb;
        font-size: 1.35rem;
        line-height: 1.5;
        margin: 0 0 8px;
    }
    .prediction-result p:last-child {
        color: #c3d2db;
        margin: 0;
    }
    .section-label {
        color: var(--teal);
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: 5px;
    }
    .stButton > button, [data-testid="stFormSubmitButton"] > button {
        border: 0;
        border-radius: 10px;
        background: linear-gradient(100deg, #55d7b8, #70baff);
        color: #07151e;
        font-weight: 700;
        min-height: 2.8rem;
    }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
        border: 0;
        color: #07151e;
        filter: brightness(1.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. "
            "Run `python train_model.py` first."
        )
    artifact = joblib.load(MODEL_PATH)
    required_keys = {"model", "feature_columns", "holdout_accuracy"}
    if not isinstance(artifact, dict) or not required_keys.issubset(artifact):
        raise ValueError("The model artifact has an unexpected format.")
    return artifact


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}.")
    return pd.read_csv(DATA_PATH)


try:
    artifact = load_artifact()
    dataset = load_dataset()
except (FileNotFoundError, ValueError, OSError) as exc:
    st.error(str(exc))
    st.stop()

model = artifact["model"]
feature_columns = artifact["feature_columns"]
if list(dataset.columns) != feature_columns + ["target"]:
    st.error(
        "Dataset columns do not match the model. Rebuild the artifact with "
        "`python train_model.py`."
    )
    st.stop()

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Machine learning · K-nearest neighbors</div>
      <h1>Heartwise<span style="color:#65e0c2">.</span></h1>
      <p>Explore the heart-health dataset, understand the model, and try an
      educational prediction with a KNN classifier.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="notice"><strong>Educational demonstration only.</strong>
    This model is trained on a small historical dataset and is not clinically
    validated. Its output is not a diagnosis, medical advice, or a calibrated
    estimate of an individual's health.</div>
    """,
    unsafe_allow_html=True,
)

overview_tab, predictor_tab, data_tab = st.tabs(
    ["Overview", "Try a prediction", "Explore the data"]
)

with overview_tab:
    st.markdown('<div class="section-label">At a glance</div>', unsafe_allow_html=True)
    st.subheader("A small dataset, a transparent baseline")
    positive_count = int((dataset["target"] == 1).sum())
    positive_share = positive_count / len(dataset)
    metric_columns = st.columns(4)
    metric_columns[0].metric("Records", f"{len(dataset):,}")
    metric_columns[1].metric("Input features", len(feature_columns))
    metric_columns[2].metric(
        "Heart disease recorded",
        f"{positive_count:,}",
        f"{positive_share:.0%} of records",
    )
    metric_columns[3].metric("Holdout accuracy", f"{artifact['holdout_accuracy']:.0%}", "33% test split")

    chart_column, model_column = st.columns([1.2, 1])
    with chart_column:
        st.markdown("#### Target distribution")
        target_counts = (
            dataset["target"]
            .value_counts()
            .reindex([0, 1], fill_value=0)
            .rename(index=TARGET_LABELS)
        )
        st.bar_chart(target_counts)
        st.caption(
            "These labels describe the source records, not a person's current health."
        )
    with model_column:
        st.markdown("#### How the model works")
        st.write(
            f"The input features are standardized, then compared with nearby "
            f"training records. The classifier uses **{artifact['n_neighbors']} "
            f"neighbors** and was trained on all {artifact['training_rows']} "
            "rows after a held-out evaluation."
        )
        st.write(
            f"Holdout accuracy: **{artifact['holdout_accuracy']:.1%}** "
            "(one random split; this is not a measure of clinical performance)."
        )

with predictor_tab:
    st.markdown('<div class="section-label">Interactive model</div>', unsafe_allow_html=True)
    st.subheader("Enter a sample profile")
    st.caption(
        "Choose the closest plain-language option. If you do not know a result, "
        "do not guess; this demo is not a medical assessment."
    )

    with st.form("patient_form"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            age = st.number_input("Age (years)", min_value=18, max_value=100, value=55)
            sex = st.selectbox("Sex", list(FEATURE_OPTIONS["sex"]))
            chest_pain = st.selectbox(
                "Chest pain description",
                list(FEATURE_OPTIONS["cp"]),
                help="Choose the description closest to the source record.",
            )
            resting_bp = st.number_input(
                "Resting blood pressure · mm Hg", min_value=60, max_value=260, value=130
            )
            cholesterol = st.number_input(
                "Cholesterol · mg/dL", min_value=80, max_value=700, value=240
            )
        with col_b:
            fasting_blood_sugar = st.selectbox(
                "Fasting blood sugar above 120 mg/dL",
                list(FEATURE_OPTIONS["fbs"]),
            )
            resting_ecg = st.selectbox(
                "Resting ECG result",
                list(FEATURE_OPTIONS["restecg"]),
                help="ECG means electrocardiogram, a recording of the heart's electrical activity.",
            )
            max_heart_rate = st.number_input(
                "Peak exercise heart rate · beats per minute",
                min_value=40,
                max_value=250,
                value=150,
            )
            exercise_angina = st.selectbox(
                "Chest discomfort during exercise",
                list(FEATURE_OPTIONS["exang"]),
            )
        with col_c:
            st.markdown("##### Exercise and imaging details")
            oldpeak = st.number_input(
                "Exercise-related ST change",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
                step=0.1,
                help="A measurement recorded during an exercise test. Use a value from a report; do not estimate it.",
            )
            slope = st.selectbox(
                "Heart tracing shape during exercise",
                list(FEATURE_OPTIONS["slope"]),
            )
            major_vessels = st.selectbox(
                "Major blood vessels seen in imaging",
                list(FEATURE_OPTIONS["ca"]),
                help="If this result is not available, choose the unclear source-data option rather than guessing.",
            )
            thal = st.selectbox(
                "Thalassemia test category",
                list(FEATURE_OPTIONS["thal"]),
                help="These are categories from the original dataset. If the result is unknown, choose Not specified.",
            )
        submitted = st.form_submit_button("Run educational prediction", use_container_width=True)

    if submitted:
        patient = pd.DataFrame(
            [
                {
                    "age": age,
                    "sex": FEATURE_OPTIONS["sex"][sex],
                    "cp": FEATURE_OPTIONS["cp"][chest_pain],
                    "trestbps": resting_bp,
                    "chol": cholesterol,
                    "fbs": FEATURE_OPTIONS["fbs"][fasting_blood_sugar],
                    "restecg": FEATURE_OPTIONS["restecg"][resting_ecg],
                    "thalach": max_heart_rate,
                    "exang": FEATURE_OPTIONS["exang"][exercise_angina],
                    "oldpeak": oldpeak,
                    "slope": FEATURE_OPTIONS["slope"][slope],
                    "ca": FEATURE_OPTIONS["ca"][major_vessels],
                    "thal": FEATURE_OPTIONS["thal"][thal],
                }
            ],
            columns=feature_columns,
        )
        predicted_target = int(model.predict(patient)[0])
        class_index = list(model.classes_).index(predicted_target)
        neighbor_share = float(model.predict_proba(patient)[0][class_index])
        neighbor_count = int(artifact["n_neighbors"])
        supporting_neighbors = int(round(neighbor_share * neighbor_count))

        result_label = (
            "were marked as having heart disease"
            if predicted_target == 1
            else "were not marked as having heart disease"
        )
        st.markdown(
            f"""
            <div class="prediction-result">
              <p class="result-eyebrow">Simple demo result</p>
              <h3>{supporting_neighbors} of {neighbor_count} similar sample records {result_label}.</h3>
              <p>These are example records with similar details, not a personal result or heart-attack chance.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        observed_ranges = dataset[feature_columns].agg(["min", "max"])
        outside_training_range = [
            column
            for column in feature_columns
            if patient.iloc[0][column] < observed_ranges.loc["min", column]
            or patient.iloc[0][column] > observed_ranges.loc["max", column]
        ]
        if outside_training_range:
            st.warning(
                "These values are outside the dataset's observed range: "
                + ", ".join(
                    FEATURE_DISPLAY_NAMES[column]
                    for column in outside_training_range
                )
                + ". The model may be less reliable for this input."
            )

with data_tab:
    st.markdown('<div class="section-label">Dataset explorer</div>', unsafe_allow_html=True)
    st.subheader("What is in the training data?")
    left, right = st.columns([1, 1.2])
    with left:
        st.markdown("#### Age distribution")
        binned_ages = pd.cut(dataset["age"], bins=10).value_counts().sort_index()
        age_counts = pd.Series(
            binned_ages.to_numpy(),
            index=[str(age_range) for age_range in binned_ages.index],
            name="Records",
        )
        st.bar_chart(age_counts)
    with right:
        st.markdown("#### How source labels are distributed")
        target_counts = (
            dataset["target"]
            .value_counts()
            .reindex([0, 1], fill_value=0)
            .rename(index=TARGET_LABELS)
            .rename("Records")
        )
        st.bar_chart(target_counts)
    st.markdown("#### Sample records")
    readable_dataset = make_readable_dataset(dataset)
    st.dataframe(readable_dataset.head(12), use_container_width=True, hide_index=True)

st.caption(
    f"Model: K-nearest neighbors · {artifact['n_neighbors']} nearby examples · "
    f"scikit-learn {artifact['sklearn_version']} · "
    "The source project is an educational classification exercise."
)
