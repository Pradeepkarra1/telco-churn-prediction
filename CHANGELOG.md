# Changelog

All notable changes to this project will be documented in this file.

## [1.0.0] - 2026-03-08

### Added

- Full feature engineering with label encoding for 16 categorical columns
- Multi-model training and comparison:
  - Random Forest Classifier
  - Logistic Regression
  - Gradient Boosting Classifier
  - Support Vector Machine (SVM)
- Hyperparameter tuning with GridSearchCV for Random Forest
- 5-fold Stratified Cross-Validation
- 12 visualizations:
  - Churn distribution bar chart
  - Monthly charges box plot by churn
  - Customer tenure histogram by churn
  - Full feature correlation heatmap
  - Churn by contract type
  - Churn by payment method
  - Churn by internet service type
  - Feature importance bar chart
  - Confusion matrix
  - ROC curve (all models)
  - Precision-Recall curve (all models)
  - Model accuracy comparison bar chart
- Multi-customer prediction with churn probabilities
- Model persistence with joblib (`.pkl` files)
- Project documentation (README, requirements, .gitignore, LICENSE)
