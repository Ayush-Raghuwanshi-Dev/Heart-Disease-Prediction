# Heart-Disease-Prediction

### 💙 Heartwise — Heart Health KNN Explorer

An interactive, educational machine-learning project built from the heart
health notebook and `heart.csv`. Explore the dataset, enter understandable
feature descriptions, and see how a K-nearest-neighbors (KNN) model votes
among similar records.

> **Important:** Heartwise is a learning demo, not a medical device. It is not
> clinically validated and must not be used to diagnose, screen, treat, or make
> health decisions. The model's neighbor vote is **not** a probability or an
> individual's risk estimate.

> **Heart-attack chance:** this project does not calculate one, including on a
> 0–5 scale. Its dataset contains a heart-disease label for existing example
> records; it was not designed or validated to predict whether someone will
> have a future heart attack.

## ✨ What you can do

- **Overview:** see the dataset size, source-label distribution, and a short
  explanation of the model.
- **Try a prediction:** use plain-language choices instead of memorizing
  numeric category codes. The result says how many of seven similar sample
  records had the corresponding dataset label. It does not show a personal
  health score or heart-attack chance.
- **Explore the data:** view the age distribution, source-label counts, and
  sample rows with readable category names.

## 🔄 How the project works

```mermaid
flowchart LR
    A[heart.csv] --> B[Check columns and labels]
    B --> C[Split data for evaluation]
    C --> D[Scale features]
    D --> E[Evaluate KNN with 7 neighbors]
    B --> F[Fit final scaler + KNN pipeline on all rows]
    F --> G[Save heart_knn_model.pkl]
    G --> H[Streamlit app]
    H --> I[Choose plain-language inputs]
    I --> J[Encode choices and scale inputs]
    J --> K[Compare with nearby training examples]
    K --> L[Show source-label vote]
```

The evaluation follows the notebook's 33% test split and `random_state=42`.
The reported accuracy is a single-split educational metric, not clinical
validation. The saved pipeline is fitted on all available rows for the app.

## 🚀 Run it locally

### Requirements

- Python 3.10
- The packages listed in `requirements.txt`

### Install, train, and start

From the project directory:

```powershell
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

Then open the local URL printed by Streamlit. Training reads `heart.csv` from
the project folder and creates `heart_knn_model.pkl` beside the scripts.
Re-run `python train_model.py` after changing the data or training code.

### Run the tests

```powershell
python -m pytest -q
```

The tests cover model serialization, data validation, readable choice
coverage, and human-friendly dataset output.

## 🧭 Input guide

| What you enter | Plain-language meaning |
| --- | --- |
| Age, resting blood pressure, cholesterol | Numeric measurements from the example record |
| Sex | Female or male, as recorded in this dataset |
| Chest pain | Typical, atypical, non-anginal, or no chest pain reported |
| Fasting blood sugar | Whether it is above 120 mg/dL |
| Resting ECG | Normal, ST/T-wave changes, or possible heart-chamber enlargement |
| Peak exercise heart rate | Highest recorded heart rate during exercise |
| Chest discomfort during exercise | Yes or no |
| Exercise-related ST change and slope | Measurements/categories from the exercise test |
| Major vessels and thalassemia category | Categories recorded in the source data; use the “not specified” option rather than guessing |

Some source entries use an unclear special category. The app preserves these
values internally so its inputs match the training data, but labels them as
unclear rather than showing raw codes.

## 📁 Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface and model interaction |
| `feature_options.py` | Plain-language choices, source-label names, and readable dataset conversion |
| `train_model.py` | Data validation, model training, and PKL generation |
| `heart_knn_model.pkl` | Fitted scaler and KNN model, plus training metadata |
| `heart.csv` | Dataset used by the notebook and app |
| `KNN Classifier Sol.ipynb` | Original analysis and model workflow |
| `test_model.py` | Focused tests for training and input presentation |
| `requirements.txt` | Python dependency list |

## 🔐 Model artifact note

The `.pkl` file is a Python pickle and can execute code when loaded. Only load
model artifacts you created yourself or obtained from a trusted source. Use a
compatible scikit-learn version; this project records the version used when
training the artifact.
