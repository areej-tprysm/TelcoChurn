
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency
from src.pipeline import get_data

# Training data
X_train, X_test, y_train, y_test = get_data()

# Create a simulated next-month dataset
future = X_train.sample(
    n=len(X_train), replace=True, random_state=42
).copy()

# Simulate changes in customer behaviour
future["tenure"] = (future["tenure"] * 0.90).clip(lower=0)
future["MonthlyCharges"] = future["MonthlyCharges"] * 1.10
future["TotalCharges"] = future["TotalCharges"] * 1.10

if "Contract" in future.columns:
    rng = np.random.default_rng(42)
    mask = rng.random(len(future)) < 0.15
    future.loc[mask, "Contract"] = "Month-to-month"

# Compare numeric and categorical features
results = []

for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
    if col in X_train.columns:
        statistic, p = ks_2samp(X_train[col], future[col])
        results.append({
            "Feature": col,
            "Test": "KS",
            "P-value": p,
            "Drift": "Yes" if p < 0.05 else "No"
        })

for col in ["Contract", "PaymentMethod", "InternetService"]:
    if col in X_train.columns:
        categories = sorted(
            set(X_train[col].dropna()) | set(future[col].dropna())
        )
        observed = [
            (X_train[col] == c).sum() for c in categories
        ]
        simulated = [
            (future[col] == c).sum() for c in categories
        ]
        _, p, _, _ = chi2_contingency([observed, simulated])
        results.append({
            "Feature": col,
            "Test": "Chi-square",
            "P-value": p,
            "Drift": "Yes" if p < 0.05 else "No"
        })

report = pd.DataFrame(results)
report["P-value"] = report["P-value"].round(5)

report.to_csv("docs/drift_report.csv", index=False)

with open("docs/drift_report.md", "w") as f:
    f.write("# Data Drift Report\n\n")
    f.write("This report compares training data with a ")
    f.write("synthetic next-month dataset. It is a simulation, ")
    f.write("not actual production data.\n\n")
    f.write(report.to_markdown(index=False))
    f.write("\n\nDrift is flagged when p-value < 0.05.\n")

print(report.to_string(index=False))
print("\nSaved docs/drift_report.csv and docs/drift_report.md")
