# Telco Customer Churn Prediction — Project Report

**Author:** Pradeep Karra  
**Date:** March 8, 2026  
**Dataset:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## 1. Problem Statement

Customer churn is a critical business challenge for telecom companies. Acquiring new customers can cost 5–25× more than retaining existing ones. This project builds a machine learning pipeline to:

- **Predict** which customers are likely to churn
- **Identify** the key features driving churn
- **Compare** multiple ML algorithms to find the best performer
- **Optimize** model performance through hyperparameter tuning

---

## 2. Dataset Overview

| Property | Value |
|---|---|
| **Source** | IBM Sample Dataset (Kaggle) |
| **Records** | 7,043 customers |
| **Features** | 21 columns |
| **Target** | `Churn` (Yes/No) |
| **Class Balance** | ~73% Stayed, ~27% Churned |

### Key Features

| Category | Features |
|---|---|
| **Demographics** | gender, SeniorCitizen, Partner, Dependents |
| **Services** | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| **Account** | Contract, PaperlessBilling, PaymentMethod, tenure, MonthlyCharges, TotalCharges |

---

## 3. Methodology

### 3.1 Data Preprocessing

1. Converted `TotalCharges` from string to numeric (11 missing values dropped)
2. Label-encoded all 16 categorical features
3. Standardized features for SVM and Logistic Regression using `StandardScaler`
4. Stratified train/test split (80/20) to preserve class distribution

### 3.2 Models Trained

| Model | Description |
|---|---|
| **Random Forest** | Ensemble of decision trees with bagging |
| **Logistic Regression** | Linear classifier with regularization |
| **Gradient Boosting** | Sequential ensemble with boosting |
| **SVM** | Support Vector Machine with RBF kernel |

### 3.3 Hyperparameter Tuning

GridSearchCV was applied to Random Forest with the following search space:

| Parameter | Values Tested |
|---|---|
| `n_estimators` | 100, 200, 300 |
| `max_depth` | None, 10, 20 |
| `min_samples_split` | 2, 5 |
| `min_samples_leaf` | 1, 2 |

### 3.4 Validation

- 5-fold Stratified K-Fold Cross-Validation on the best model
- Metrics: Accuracy, Precision, Recall, F1-Score, AUC-ROC

---

## 4. Key Findings

### 4.1 Feature Importance

The top drivers of customer churn (based on Random Forest feature importance):

1. **TotalCharges** — Higher total spend correlates with loyalty
2. **tenure** — Longer tenure customers are far less likely to churn
3. **MonthlyCharges** — Higher monthly bills increase churn risk
4. **Contract** — Month-to-month contracts have the highest churn rate
5. **InternetService** — Fiber optic customers churn more than DSL

### 4.2 Business Insights

- **Month-to-month contracts** have significantly higher churn → offer incentives for annual contracts
- **Fiber optic customers** churn more often → investigate service quality or pricing
- **Electronic check payment** correlates with higher churn → encourage auto-pay enrollment
- **New customers (< 12 months)** are the highest risk group → implement onboarding programs
- **Customers without tech support or online security** churn more → bundle value-added services

---

## 5. Visualizations Produced

| # | Visualization | Purpose |
|---|---|---|
| 1 | Churn Distribution | Class balance overview |
| 2 | Monthly Charges Box Plot | Comparing charge distributions |
| 3 | Tenure Histogram | Time-to-churn patterns |
| 4 | Correlation Heatmap | Feature relationships |
| 5 | Churn by Contract Type | Contract impact on churn |
| 6 | Churn by Payment Method | Payment method impact |
| 7 | Churn by Internet Service | Service type impact |
| 8 | Feature Importance | Key churn drivers |
| 9 | Confusion Matrix | Model error analysis |
| 10 | ROC Curve | Discrimination ability |
| 11 | Precision-Recall Curve | Performance on minority class |
| 12 | Model Comparison | Side-by-side accuracy |

---

## 6. Future Improvements

- **SMOTE** — Handle class imbalance with synthetic oversampling
- **XGBoost / LightGBM** — Test advanced gradient boosting frameworks
- **Neural Network** — Explore deep learning approaches
- **Feature Engineering** — Create interaction and polynomial features
- **Web Dashboard** — Build a Streamlit or Flask app for real-time predictions
- **Deployment** — Deploy model as a REST API

---

## 7. How to Reproduce

```bash
# Clone the repository
git clone https://github.com/Pradeepkarra1/telco-churn-prediction.git
cd telco-churn-prediction

# Install dependencies
pip install -r requirements.txt

# Download dataset from Kaggle and update path in churn_prediction.py
# Run
python churn_prediction.py
```

---

## 8. References

- [IBM Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Seaborn Visualization Library](https://seaborn.pydata.org/)
