# ❤️ HeartGuard AI — Heart Disease Risk Predictor

A web-based machine learning application that predicts heart disease risk
using 13 clinical parameters. Built with **Flask** and a **Random Forest** classifier.

---

## ⚡ Quick Start (3 steps)

### Step 1 — Install dependencies
Open a terminal in this folder and run:
```bash
pip install -r requirements.txt
```

### Step 2 — Train the model
```bash
python train_model.py
```
> This reads `heart.csv`, trains the model, and saves `model/model.pkl`.

### Step 3 — Run the app
```bash
python app.py
```
Open your browser: **http://localhost:5000**

---

## 📁 Project Structure

```
heart_disease_predictor/
│
├── app.py              ← Flask routes & prediction logic
├── train_model.py      ← Model training script (run once)
├── model.py            ← Model loader utility
├── charts.py           ← Matplotlib chart generation
├── requirements.txt    ← Python dependencies
├── heart.csv           ← UCI Heart Disease dataset  ← YOU MUST ADD THIS
│
├── model/
│   ├── model.pkl       ← Trained RF model (auto-created)
│   └── features.pkl    ← Feature list   (auto-created)
│
├── static/
│   └── risk.png        ← Generated chart (auto-created per prediction)
│
├── templates/
│   ├── base.html       ← Shared layout & nav
│   ├── index.html      ← Landing page
│   ├── predict.html    ← Health parameter form
│   ├── result.html     ← Results & visualisation
│   └── about.html      ← About / documentation
│
└── .vscode/
    ├── launch.json     ← VS Code run configs (F5 to run)
    └── settings.json   ← Editor settings
```

---

## 📊 Dataset

Download `heart.csv` from the UCI Heart Disease dataset and place it in the project root.

The file should have these 14 columns:
`age, sex, cp, trestbps, chol, fbs, restecg, thalch, exang, oldpeak, slope, ca, thal, num`

---

## 🧠 Model Details

| Property | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| n_estimators | 100 |
| Accuracy | ~85% |
| Input features | 13 clinical parameters |
| Risk tiers | Low / Medium / High |

---

## 🖥️ VS Code Usage

- Press **F5** → select **"▶ Run Flask App"** to launch
- Select **"🧠 Train Model"** to retrain from terminal
- Install the **Jinja** extension for template syntax highlighting

---

## ⚠️ Disclaimer

This tool is for **educational purposes only**.  
It is **not a substitute** for professional medical advice.
