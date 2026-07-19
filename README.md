# Cervical Cancer Detection Using Machine Learning

Predicts cervical cancer risk from patient risk-factor data using and comparing
three classifiers: SVM, Random Forest, and XGBoost.

## Dataset

UCI Machine Learning Repository — "Cervical Cancer (Risk Factors) Data Set"
https://archive.ics.uci.edu/dataset/383/cervical+cancer+risk+factors

Contains demographic, habit, and medical history data for 858 patients
(e.g. age, number of pregnancies, smoking history, STD history), with the
biopsy result (`Biopsy` column: 1 = cancer detected, 0 = not detected) used
as the prediction target.

**Note:** the dataset is not included in this repo (medical data licensing) —
download the CSV from the link above and place it in `data/risk_factors_cervical_cancer.csv`
before running the scripts.

## Pipeline

1. **Preprocessing** (`01_preprocess.py`)
   - Replaces the dataset's `"?"` missing-value markers with proper NaN values
   - Drops columns missing more than 50% of their data
   - Fills remaining missing values with the column median
   - Splits into stratified train/test sets (keeps the same proportion of
     positive/negative cases in both, since the dataset is imbalanced)

2. **Model Training** (`02_train_models.py`)
   - **SVM** — features are standardized first (SVM is sensitive to feature scale)
   - **Random Forest** — trained on raw (unscaled) features
   - **XGBoost** — uses `scale_pos_weight` to account for class imbalance
   - All three save trained models to `models/` using `joblib`

3. **Evaluation** (`03_evaluate.py`)
   - Reports accuracy, precision, recall, F1-score, and a confusion matrix
     for each model

## Why these three models?

- **SVM** handles high-dimensional, moderately-sized medical datasets well
  and finds a clear decision boundary between classes.
- **Random Forest** is robust to noisy/irrelevant features (common in survey-style
  medical data) and gives feature importance for free.
- **XGBoost** typically achieves the strongest performance on structured/tabular
  data through gradient boosting, and handles class imbalance explicitly.

## Why recall matters more than accuracy here

In medical screening, a **false negative** (telling a patient they're cancer-free
when they're not) is far more costly than a false positive (an extra follow-up
test). Because of this, recall (the fraction of actual positive cases correctly
caught) is a more meaningful metric here than plain accuracy, especially since
the dataset itself is heavily imbalanced — a model that just always predicts
"negative" would already show high accuracy on it.

## Setup & usage

```bash
pip install -r requirements.txt

# 1. Place the downloaded dataset at data/risk_factors_cervical_cancer.csv

# 2. Preprocess the data
python 01_preprocess.py

# 3. Train all three models
python 02_train_models.py

# 4. Evaluate and compare model performance
python 03_evaluate.py
```

## Project structure

```
cervical_cancer_project/
├── 01_preprocess.py
├── 02_train_models.py
├── 03_evaluate.py
├── data/
│   └── (place risk_factors_cervical_cancer.csv here)
├── models/               # saved trained models (generated after training)
└── requirements.txt
```

## Possible improvements

- Use SMOTE (oversampling) as an alternative way to handle class imbalance
- Add cross-validation instead of a single train/test split for more
  robust performance estimates
- Add SHAP values to explain individual predictions (important for
  medical model interpretability)
