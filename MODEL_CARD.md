# Telco Churn Prediction – Model Card

## 1. Model Overview
- **Project:** Telco Customer Churn Prediction
- **Task:** Binary classification
- **Goal:** Predict whether a customer is likely to leave the telecom company.
- **Selected Model:** Tuned Logistic Regression
- **Algorithm:** Logistic Regression (C = 1.96)
- **Decision Threshold:** 0.16

## 2. Dataset
- **Dataset:** Telco Customer Churn
- **Target:** Churn
- **Features:** Customer tenure, monthly charges, contract type, internet service, payment method, and other customer details.
- **Split:** 80% training, 20% testing.
- **Random State:** 42
- **Stratification:** Yes

## 3. Model Performance

| Metric | Test Score |
|---|---:|
| PR-AUC | 0.6341 |
| ROC-AUC | 0.8423 |
| Accuracy | 0.6735 |
| Precision | 0.4434 |
| Recall | 0.9011 |
| F1 Score | 0.5944 |

## 4. Model Selection
The tuned Logistic Regression model was selected based on its cross-validation PR-AUC of approximately 0.662.

## 5. Intended Use
- Identify customers who may churn.
- Help businesses identify customers who may need retention offers.

## 6. Limitations
- Predictions depend on the quality of the input data.
- Customer behaviour may change over time.
- The model may produce false positives and false negatives.
- Performance may differ across customer segments.

## 7. Deployment
- API: FastAPI
- Containerization: Docker
- CI: GitHub Actions
- Model loading: Joblib
