# Data Drift Report

This report compares training data with a synthetic next-month dataset. It is a simulation, not actual production data.

| Feature         | Test       |   P-value | Drift   |
|:----------------|:-----------|----------:|:--------|
| tenure          | KS         |   0       | Yes     |
| MonthlyCharges  | KS         |   0       | Yes     |
| TotalCharges    | KS         |   0.00218 | Yes     |
| Contract        | Chi-square |   0       | Yes     |
| PaymentMethod   | Chi-square |   0.39321 | No      |
| InternetService | Chi-square |   0.25558 | No      |

Drift is flagged when p-value < 0.05.
