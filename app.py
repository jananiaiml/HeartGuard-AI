"""
app.py
------
Main Flask application for the Heart Disease Risk Predictor.

Routes
------
GET  /          → Landing page
GET  /predict   → Health-parameter form
POST /predict   → Runs prediction, stores result in session, redirects
GET  /result    → Displays results page
GET  /about     → About / documentation page
"""

import os
import numpy as np
from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash
)

from model  import load_model, load_features
from charts import generate_risk_chart

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "hd-predictor-secret-2024")

# Load model artefacts once at startup
try:
    MODEL    = load_model()
    FEATURES = load_features()
    print(f"[OK] Model loaded  |  Features: {FEATURES}")
except FileNotFoundError as e:
    MODEL, FEATURES = None, []
    print(f"[WARN] {e}")

# ── Risk classification thresholds ────────────────────────────────────────────
def classify_risk(prob: float) -> str:
    """Map 0–1 probability to Low / Medium / High."""
    if prob < 0.30:
        return "Low"
    elif prob < 0.70:
        return "Medium"
    return "High"

# ── Recommendations keyed by risk level ───────────────────────────────────────
RECOMMENDATIONS = {
    "Low": [
        {
            "icon": "✅",
            "title": "Maintain Your Lifestyle",
            "text": (
                "Your risk is low. Keep up regular physical activity "
                "(≥150 min/week moderate exercise), a balanced diet, "
                "and annual health check-ups."
            ),
        },
        {
            "icon": "🥗",
            "title": "Heart-Healthy Diet",
            "text": (
                "Continue eating plenty of fruits, vegetables, whole grains, "
                "and lean proteins. Limit saturated fats, trans fats, and excess sodium."
            ),
        },
        {
            "icon": "🩺",
            "title": "Regular Screening",
            "text": (
                "Even at low risk, schedule routine blood pressure, cholesterol, "
                "and blood glucose checks at least once a year."
            ),
        },
    ],
    "Medium": [
        {
            "icon": "⚠️",
            "title": "Consult Your Doctor",
            "text": (
                "A moderate risk warrants a visit to your GP or cardiologist. "
                "Share these results and request a comprehensive cardiac evaluation."
            ),
        },
        {
            "icon": "🏃",
            "title": "Increase Physical Activity",
            "text": (
                "Aim for at least 30 minutes of moderate-intensity aerobic exercise "
                "five days a week. Even brisk walking significantly reduces risk."
            ),
        },
        {
            "icon": "🚭",
            "title": "Address Risk Factors",
            "text": (
                "If you smoke, seek cessation support. Manage stress through "
                "mindfulness or yoga. Limit alcohol to recommended guidelines."
            ),
        },
    ],
    "High": [
        {
            "icon": "🚨",
            "title": "Seek Medical Attention Promptly",
            "text": (
                "A high risk score requires urgent review by a cardiologist. "
                "Do not delay — early intervention is critical for preventing events."
            ),
        },
        {
            "icon": "💊",
            "title": "Medication Review",
            "text": (
                "Your physician may recommend medications to control blood pressure, "
                "cholesterol, or blood sugar. Follow prescribed regimens strictly."
            ),
        },
        {
            "icon": "📋",
            "title": "Lifestyle Overhaul",
            "text": (
                "Adopt a structured cardiac rehab diet, eliminate smoking and excess "
                "alcohol, and follow a supervised exercise programme under medical guidance."
            ),
        },
    ],
}

# ── Feature metadata for the result summary grid ──────────────────────────────
FEATURE_META = {
    "age":      {"label": "Age",                 "unit": "years"},
    "sex":      {"label": "Sex",                 "unit": "0=F / 1=M"},
    "cp":       {"label": "Chest Pain Type",     "unit": "0–3"},
    "trestbps": {"label": "Resting BP",          "unit": "mmHg"},
    "chol":     {"label": "Cholesterol",         "unit": "mg/dl"},
    "fbs":      {"label": "Fasting Blood Sugar", "unit": ">120 mg/dl"},
    "restecg":  {"label": "Resting ECG",         "unit": "0–2"},
    "thalch":   {"label": "Max Heart Rate",      "unit": "bpm"},
    "exang":    {"label": "Exercise Angina",     "unit": "0=No / 1=Yes"},
    "oldpeak":  {"label": "ST Depression",       "unit": "mm"},
    "slope":    {"label": "ST Slope",            "unit": "0–2"},
    "ca":       {"label": "Major Vessels",       "unit": "0–3"},
    "thal":     {"label": "Thalassemia",         "unit": "0–3"},
}

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html")

    if MODEL is None:
        flash("Model not loaded. Please run train_model.py first.", "error")
        return redirect(url_for("predict"))

    # ── Extract form values ──────────────────────────────────────────────────
    try:
        raw = {feat: float(request.form.get(feat, 0)) for feat in FEATURES}
    except ValueError:
        flash("Invalid input detected. Please check all fields.", "error")
        return redirect(url_for("predict"))

    input_array = np.array([[raw[f] for f in FEATURES]])

    # ── Predict ──────────────────────────────────────────────────────────────
    proba      = MODEL.predict_proba(input_array)[0]   # [P(no disease), P(disease)]
    disease_p  = float(proba[1])
    risk_pct   = round(disease_p * 100, 2)
    risk_level = classify_risk(disease_p)
    safe_pct   = round(100 - risk_pct, 2)

    # ── Chart ─────────────────────────────────────────────────────────────────
    generate_risk_chart(risk_pct, risk_level)

    # ── Store result in session ───────────────────────────────────────────────
    session["result"] = {
        "risk_pct":    risk_pct,
        "safe_pct":    safe_pct,
        "risk_level":  risk_level,
        "disease_p":   round(disease_p * 100, 1),
        "no_disease_p": round(proba[0] * 100, 1),
        "inputs":      raw,
        "recs":        RECOMMENDATIONS[risk_level],
    }

    return redirect(url_for("result"))


@app.route("/result")
def result():
    data = session.get("result")
    if not data:
        return redirect(url_for("predict"))
    return render_template(
        "result.html",
        **data,
        feature_meta=FEATURE_META,
    )


@app.route("/about")
def about():
    return render_template("about.html", features=FEATURE_META)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
