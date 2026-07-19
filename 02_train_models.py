"""
Step 2: Model Training
------------------------
Trains three classifiers on the preprocessed data: SVM, Random Forest,
and XGBoost. Each model is saved to disk so it can be reloaded for
evaluation without retraining.
"""

import pandas as pd
import joblib
import os
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"


def load_processed_data():
    X_train = pd.read_csv(f"{PROCESSED_DIR}/X_train.csv")
    y_train = pd.read_csv(f"{PROCESSED_DIR}/y_train.csv").squeeze()
    return X_train, y_train


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    X_train, y_train = load_processed_data()

    # SVM is sensitive to feature scale, so we standardize features first
    # (mean=0, std=1). We save the scaler too, since the same transform
    # must be applied to test data later.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")

    print("[INFO] Training SVM...")
    svm_model = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)
    svm_model.fit(X_train_scaled, y_train)
    joblib.dump(svm_model, f"{MODELS_DIR}/svm_model.pkl")

    print("[INFO] Training Random Forest...")
    # Random Forest doesn't need feature scaling — it splits on raw values
    rf_model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42
    )
    rf_model.fit(X_train, y_train)
    joblib.dump(rf_model, f"{MODELS_DIR}/rf_model.pkl")

    print("[INFO] Training XGBoost...")
    # scale_pos_weight helps XGBoost handle the class imbalance
    # (few positive cancer cases vs many negative ones)
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=pos_weight,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
    )
    xgb_model.fit(X_train, y_train)
    joblib.dump(xgb_model, f"{MODELS_DIR}/xgb_model.pkl")

    print("[INFO] All models trained and saved to models/")


if __name__ == "__main__":
    main()
