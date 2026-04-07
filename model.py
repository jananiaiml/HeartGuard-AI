"""
model.py
--------
Helper module for loading the trained model and feature list from disk.
Centralises pickle I/O so app.py stays clean.
"""

import os
import pickle

MODEL_PATH   = os.path.join(os.path.dirname(__file__), "model", "model.pkl")
FEATURE_PATH = os.path.join(os.path.dirname(__file__), "model", "features.pkl")

FALLBACK_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalch", "exang",
    "oldpeak", "slope", "ca", "thal",
]


def load_model():
    """Return the trained RandomForestClassifier."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "model/model.pkl not found. Run `python train_model.py` first."
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def load_features():
    """Return the list of feature names used during training."""
    if not os.path.exists(FEATURE_PATH):
        return FALLBACK_FEATURES
    with open(FEATURE_PATH, "rb") as f:
        return pickle.load(f)
