"""
Step 3: Model Evaluation
--------------------------
Loads the trained models and the held-out test set, then reports
accuracy, precision, recall, F1-score, and a confusion matrix for
each model so their performance can be compared.
"""

import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"


def load_test_data():
    X_test = pd.read_csv(f"{PROCESSED_DIR}/X_test.csv")
    y_test = pd.read_csv(f"{PROCESSED_DIR}/y_test.csv").squeeze()
    return X_test, y_test


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)

    print(f"\n{'=' * 50}")
    print(f"Model: {name}")
    print(f"{'=' * 50}")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))


def main():
    X_test, y_test = load_test_data()

    scaler = joblib.load(f"{MODELS_DIR}/scaler.pkl")
    X_test_scaled = scaler.transform(X_test)

    svm_model = joblib.load(f"{MODELS_DIR}/svm_model.pkl")
    rf_model = joblib.load(f"{MODELS_DIR}/rf_model.pkl")
    xgb_model = joblib.load(f"{MODELS_DIR}/xgb_model.pkl")

    evaluate_model("SVM", svm_model, X_test_scaled, y_test)
    evaluate_model("Random Forest", rf_model, X_test, y_test)
    evaluate_model("XGBoost", xgb_model, X_test, y_test)


if __name__ == "__main__":
    main()
