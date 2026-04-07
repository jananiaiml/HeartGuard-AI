
import os
import pickle
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ── 1. Load data ──────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "heart.csv")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "heart.csv not found. Place the UCI Heart Disease CSV in the project root."
    )

df = pd.read_csv(DATA_PATH)
print(f"[INFO] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# ── 2. Clean ──────────────────────────────────────────────────────────────────
df.dropna(inplace=True)

# Factorise any string/object columns the dataset may contain
for col in df.select_dtypes(include=["object"]).columns:
    df[col], _ = pd.factorize(df[col])

# ── 3. Target column ─────────────────────────────────────────────────────────
# UCI target is 0 (no disease) or 1–4 (disease present) → binarise
TARGET = "num"
if TARGET not in df.columns:
    # Some versions ship with "target" already binarised
    TARGET = "target"

df[TARGET] = (df[TARGET] > 0).astype(int)

# ── 4. Features ───────────────────────────────────────────────────────────────
EXPECTED_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalch", "exang",
    "oldpeak", "slope", "ca", "thal",
]

# Keep only features that actually exist in this CSV
features = [f for f in EXPECTED_FEATURES if f in df.columns]
X = df[features]
y = df[TARGET]

print(f"[INFO] Features used: {features}")
print(f"[INFO] Class distribution:\n{y.value_counts()}")

# ── 5. Split ──────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ── 6. Train ──────────────────────────────────────────────────────────────────
clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

# ── 7. Evaluate ───────────────────────────────────────────────────────────────
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n[RESULT] Accuracy : {acc * 100:.2f}%")
print("[RESULT] Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))

# ── 8. Save ───────────────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)

with open("model/model.pkl", "wb") as f:
    pickle.dump(clf, f)

with open("model/features.pkl", "wb") as f:
    pickle.dump(features, f)

print("[SAVED] model/model.pkl")
print("[SAVED] model/features.pkl")
print("\nTraining complete. Run `python app.py` to start the web server.")
