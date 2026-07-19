"""
Step 1: Data Preprocessing
----------------------------
Loads the raw Cervical Cancer Risk Factors dataset (UCI ML Repository),
cleans it, handles missing values, and splits it into train/test sets
for model training.

Dataset source (download manually and place in data/ folder as
"risk_factors_cervical_cancer.csv"):
https://archive.ics.uci.edu/dataset/383/cervical+cancer+risk+factors

Target column used: "Biopsy" (1 = cancer detected, 0 = not detected)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

DATA_PATH = "data/risk_factors_cervical_cancer.csv"
TARGET_COLUMN = "Biopsy"


def load_and_clean_data(path):
    df = pd.read_csv(path)

    # The dataset uses "?" for missing values instead of NaN — fix that first
    df = df.replace("?", np.nan)

    # Convert every column to numeric (they load as text because of the "?" placeholders)
    df = df.apply(pd.to_numeric, errors="coerce")

    # Some columns (like STDs-related ones) have too many missing values to be
    # reliably imputed — drop columns missing more than 50% of their data
    threshold = len(df) * 0.5
    df = df.dropna(axis=1, thresh=threshold)

    # For the remaining missing values, fill with the column median —
    # simple and robust for skewed medical data
    df = df.fillna(df.median(numeric_only=True))

    return df


def main():
    print("[INFO] Loading and cleaning dataset...")
    df = load_and_clean_data(DATA_PATH)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    print(f"[INFO] Dataset shape after cleaning: {df.shape}")
    print(f"[INFO] Class balance:\n{y.value_counts()}")

    # stratify=y keeps the same proportion of positive/negative cases in
    # both train and test sets — important since this dataset is imbalanced
    # (far fewer positive cancer cases than negative)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    os.makedirs("data/processed", exist_ok=True)
    X_train.to_csv("data/processed/X_train.csv", index=False)
    X_test.to_csv("data/processed/X_test.csv", index=False)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)

    print("[INFO] Preprocessing complete. Files saved in data/processed/")


if __name__ == "__main__":
    main()
