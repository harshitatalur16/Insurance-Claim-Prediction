"""
train_model.py
--------------
Preprocesses the dataset, trains a Random Forest classifier,
evaluates it, and saves the trained model + encoder to disk.

Run: python train_model.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

# ── 1. Load dataset (generate first if missing) ───────────────────────────────
DATA_PATH = os.path.join("data", "insurance_claims.csv")

if not os.path.exists(DATA_PATH):
    print("Dataset not found — generating it now …")
    import generate_dataset  # runs the generation script

df = pd.read_csv(DATA_PATH)
print(f"✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} cols\n")

# ── 2. Preprocessing ──────────────────────────────────────────────────────────
# Separate features and target
X = df.drop(columns=["Claim"])
y = df["Claim"]

# Identify categorical columns
cat_cols = ["Gender", "VehicleType", "PolicyType"]
num_cols = ["Age", "DrivingScore", "PreviousClaims", "AccidentHistory"]

# Label-encode each categorical column and save encoders
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le
    print(f"   Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Encode target
target_le = LabelEncoder()
y_encoded = target_le.fit_transform(y)   # No→0, Yes→1
encoders["Claim"] = target_le
print(f"\n   Target classes: {dict(zip(target_le.classes_, target_le.transform(target_le.classes_)))}\n")

# Scale numerical features
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# ── 3. Train / Test split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
)
print(f"Train size: {len(X_train)} | Test size: {len(X_test)}\n")

# ── 4. Train Random Forest ────────────────────────────────────────────────────
print("Training Random Forest …")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42,
    class_weight="balanced",   # handles class imbalance
)
rf.fit(X_train, y_train)

# ── 5. Evaluate ───────────────────────────────────────────────────────────────
y_pred = rf.predict(X_test)
acc    = accuracy_score(y_test, y_pred)

print("=" * 55)
print(f"  Accuracy : {acc*100:.2f}%")
print("=" * 55)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_le.classes_))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"          Predicted No   Predicted Yes")
print(f"Actual No     {cm[0][0]:<10}   {cm[0][1]}")
print(f"Actual Yes    {cm[1][0]:<10}   {cm[1][1]}")
print()

# ── 6. Feature importance ─────────────────────────────────────────────────────
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Feature Importances:")
for feat, imp in feat_imp.items():
    bar = "█" * int(imp * 50)
    print(f"  {feat:<20} {imp:.4f}  {bar}")

# ── 7. Save artefacts ─────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)

joblib.dump(rf,       os.path.join("model", "random_forest.pkl"))
joblib.dump(scaler,   os.path.join("model", "scaler.pkl"))
joblib.dump(encoders, os.path.join("model", "encoders.pkl"))

print("\n✅ Saved:")
print("   model/random_forest.pkl")
print("   model/scaler.pkl")
print("   model/encoders.pkl")
