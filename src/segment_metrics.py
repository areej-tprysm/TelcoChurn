
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.pipeline import get_data

# Load the trained model
model = joblib.load("models/best_model.joblib")

# Get the same train/test split used in training
X_train, X_test, y_train, y_test = get_data()

# Predict churn probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Use the project's decision threshold
threshold = 0.16
predictions = (probabilities >= threshold).astype(int)

# Calculate metrics separately for each contract type
results = []

for contract in X_test["Contract"].unique():
    mask = X_test["Contract"] == contract

    actual = y_test[mask]
    predicted = predictions[mask]

    results.append({
        "Contract": contract,
        "Customers": len(actual),
        "Accuracy": round(accuracy_score(actual, predicted), 3),
        "Precision": round(
            precision_score(actual, predicted, zero_division=0), 3
        ),
        "Recall": round(
            recall_score(actual, predicted, zero_division=0), 3
        ),
        "F1 Score": round(
            f1_score(actual, predicted, zero_division=0), 3
        )
    })

# Display and save results
report = pd.DataFrame(results)

print("\nPerformance by Contract Type:")
print(report.to_string(index=False))

report.to_csv("docs/segment_performance.csv", index=False)
print("\nSaved to docs/segment_performance.csv")
