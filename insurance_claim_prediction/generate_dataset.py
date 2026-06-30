"""
generate_dataset.py
-------------------
Automatically generates a realistic synthetic dataset for Insurance Claim Prediction.
Run this script once before training: python generate_dataset.py
"""

import numpy as np
import pandas as pd
import os

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)
N = 2000  # number of rows

# ── Feature generation ───────────────────────────────────────────────────────
age             = np.random.randint(18, 70, size=N)
gender          = np.random.choice(["Male", "Female"], size=N)
vehicle_type    = np.random.choice(["Sedan", "SUV", "Truck", "Motorcycle"], size=N,
                                   p=[0.40, 0.30, 0.20, 0.10])
driving_score   = np.random.randint(20, 100, size=N)   # higher = safer driver
previous_claims = np.random.randint(0, 6, size=N)      # 0-5 prior claims
accident_history= np.random.randint(0, 4, size=N)      # 0-3 recorded accidents
policy_type     = np.random.choice(["Basic", "Standard", "Premium"], size=N,
                                   p=[0.35, 0.40, 0.25])

# ── Target: logical claim probability ────────────────────────────────────────
# Claim likelihood rises with accidents, prior claims, low driving score, youth
claim_prob = (
    0.05                                        # base rate
    + 0.15 * (accident_history >= 1)            # any accident history
    + 0.15 * (accident_history >= 2)            # repeat accidents
    + 0.10 * (previous_claims >= 2)             # multiple prior claims
    + 0.10 * (driving_score < 50)               # poor driver score
    + 0.05 * (age < 25)                         # young driver
    + 0.05 * (vehicle_type == "Motorcycle")     # riskier vehicle
    + 0.05 * (policy_type == "Basic")           # minimal coverage often = riskier drivers
)

# Clip to valid probability range [0, 1]
claim_prob = np.clip(claim_prob, 0, 1)

# Draw binary outcome
claim = np.where(np.random.rand(N) < claim_prob, "Yes", "No")

# ── Assemble DataFrame ───────────────────────────────────────────────────────
df = pd.DataFrame({
    "Age":              age,
    "Gender":           gender,
    "VehicleType":      vehicle_type,
    "DrivingScore":     driving_score,
    "PreviousClaims":   previous_claims,
    "AccidentHistory":  accident_history,
    "PolicyType":       policy_type,
    "Claim":            claim,
})

# ── Save ─────────────────────────────────────────────────────────────────────
os.makedirs("data", exist_ok=True)
out_path = os.path.join("data", "insurance_claims.csv")
df.to_csv(out_path, index=False)

print(f"✅ Dataset saved → {out_path}")
print(f"   Rows     : {len(df)}")
print(f"   Columns  : {list(df.columns)}")
print(f"   Claim=Yes: {(df['Claim']=='Yes').sum()} ({(df['Claim']=='Yes').mean()*100:.1f}%)")
print(f"   Claim=No : {(df['Claim']=='No').sum()} ({(df['Claim']=='No').mean()*100:.1f}%)")
