# Data Dictionary — Telco Customer Churn Dataset

## Dataset Information

- **Source:** [IBM Sample Dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Records:** 7,043 customers
- **Columns:** 21

---

## Column Descriptions

| # | Column | Type | Description | Values |
|---|---|---|---|---|
| 1 | `customerID` | String | Unique customer identifier | — (dropped before modeling) |
| 2 | `gender` | Categorical | Customer gender | Male, Female |
| 3 | `SeniorCitizen` | Binary | Whether customer is 65+ | 0 = No, 1 = Yes |
| 4 | `Partner` | Categorical | Has a partner | Yes, No |
| 5 | `Dependents` | Categorical | Has dependents | Yes, No |
| 6 | `tenure` | Numeric | Months with company | 0 – 72 |
| 7 | `PhoneService` | Categorical | Has phone service | Yes, No |
| 8 | `MultipleLines` | Categorical | Has multiple lines | Yes, No, No phone service |
| 9 | `InternetService` | Categorical | Internet provider type | DSL, Fiber optic, No |
| 10 | `OnlineSecurity` | Categorical | Has online security add-on | Yes, No, No internet service |
| 11 | `OnlineBackup` | Categorical | Has online backup add-on | Yes, No, No internet service |
| 12 | `DeviceProtection` | Categorical | Has device protection | Yes, No, No internet service |
| 13 | `TechSupport` | Categorical | Has tech support | Yes, No, No internet service |
| 14 | `StreamingTV` | Categorical | Has streaming TV | Yes, No, No internet service |
| 15 | `StreamingMovies` | Categorical | Has streaming movies | Yes, No, No internet service |
| 16 | `Contract` | Categorical | Contract term | Month-to-month, One year, Two year |
| 17 | `PaperlessBilling` | Categorical | Uses paperless billing | Yes, No |
| 18 | `PaymentMethod` | Categorical | Payment method | Electronic check, Mailed check, Bank transfer (auto), Credit card (auto) |
| 19 | `MonthlyCharges` | Numeric | Monthly charge amount | 18.25 – 118.75 |
| 20 | `TotalCharges` | Numeric | Total charges to date | 18.80 – 8,684.80 |
| 21 | `Churn` | Binary (Target) | Customer churned | Yes = 1, No = 0 |

---

## Data Quality Notes

- `TotalCharges` contains 11 rows with blank strings (not numeric) → converted with `pd.to_numeric(errors="coerce")` and rows dropped
- `SeniorCitizen` is already binary (0/1), unlike other categorical columns
- No duplicate `customerID` values in the dataset
- Class imbalance: approximately 73% No Churn vs 27% Churn
