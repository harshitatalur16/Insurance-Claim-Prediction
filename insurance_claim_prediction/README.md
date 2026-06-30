# 🛡️ Insurance Claim Prediction — End-to-End ML Project

A complete Machine Learning project that predicts whether an insurance policyholder
is at **High Risk** or **Low Risk** of filing a claim, powered by a Random Forest
classifier and a Streamlit web app.

---

## 📁 Project Structure

```
insurance_claim_prediction/
│
├── data/
│   └── insurance_claims.csv      ← auto-generated synthetic dataset
│
├── model/
│   ├── random_forest.pkl         ← trained model (auto-saved)
│   ├── scaler.pkl                ← feature scaler (auto-saved)
│   └── encoders.pkl              ← label encoders (auto-saved)
│
├── generate_dataset.py           ← creates the synthetic CSV dataset
├── train_model.py                ← trains & evaluates the ML model
├── app.py                        ← Streamlit web application
├── requirements.txt              ← Python dependencies
└── README.md                     ← this file
```

---

## ⚙️ Setup & Run

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### 2 — (Optional) Generate dataset & train model manually

The app does this automatically on first launch, but you can also run these
steps yourself to see training metrics in the terminal:

```bash
python generate_dataset.py   # creates data/insurance_claims.csv
python train_model.py        # trains the model, prints accuracy & report
```

### 3 — Launch the web app

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

> **First launch**: if `model/` artefacts are missing, the app will auto-generate
> the dataset and train the model before showing the UI (takes ~15 seconds).

---

## 🗃️ Dataset Details

| Feature          | Type        | Description                              |
|------------------|-------------|------------------------------------------|
| Age              | Numeric     | Driver age (18–69)                       |
| Gender           | Categorical | Male / Female                            |
| VehicleType      | Categorical | Sedan / SUV / Truck / Motorcycle         |
| DrivingScore     | Numeric     | Telematics score (20–99; higher = safer) |
| PreviousClaims   | Numeric     | Number of past claims (0–5)              |
| AccidentHistory  | Numeric     | Recorded accidents (0–3)                 |
| PolicyType       | Categorical | Basic / Standard / Premium               |
| **Claim**        | **Target**  | **Yes / No**                             |

**Logical rules used during generation:**
- More accident history → higher claim probability
- Low driving score → higher claim probability
- More previous claims → higher claim probability
- Young drivers (<25) → slightly higher risk
- Motorcycle riders → slightly higher risk

---

## 🤖 Model Details

- **Algorithm**: Random Forest Classifier (200 trees, max depth 8)
- **Preprocessing**: Label Encoding for categoricals, Standard Scaling for numerics
- **Train/Test split**: 80 / 20
- **Class balancing**: `class_weight="balanced"` to handle imbalance
- **Typical accuracy**: ~78–84% on test set

---

## 🖥️ App Features

- Clean two-column input form
- Instant **High Risk 🚨** / **Low Risk ✅** verdict
- Probability gauge bar
- Collapsible input summary table

---

## 🐍 Python Version

Tested on **Python 3.9+**. Recommended: 3.10 or 3.11.
