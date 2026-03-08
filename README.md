# Telco Customer Churn Prediction

A machine learning project that predicts customer churn for a telecom company using the [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset.

## Features

- **Full Feature Engineering** — Encodes all 16 categorical columns (Contract, PaymentMethod, InternetService, etc.)
- **Multi-Model Comparison** — Trains and compares Random Forest, Logistic Regression, Gradient Boosting, and SVM
- **Hyperparameter Tuning** — GridSearchCV on Random Forest for optimal parameters
- **Cross-Validation** — 5-fold Stratified K-Fold for robust accuracy estimates
- **Rich Visualizations**:
  - Churn distribution
  - Monthly charges & tenure by churn status
  - Churn by contract type, payment method, and internet service
  - Correlation heatmap
  - Feature importance
  - ROC curve & Precision-Recall curve (all models)
  - Model accuracy comparison
  - Confusion matrix
- **Multi-Customer Prediction** — Predicts churn probability for multiple customer profiles

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

1. Download the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) CSV file
2. Update the `data_path` variable in `churn_prediction.py` to point to your CSV location
3. Run the script:

```bash
python churn_prediction.py
```

## Output

- **Console**: Model accuracy comparisons, classification reports, cross-validation scores, and customer predictions
- **Plots**: 12 interactive matplotlib/seaborn visualizations
- **Saved Models**: `churn_model.pkl` (best model) and `churn_model_tuned.pkl` (tuned Random Forest)

## Documentation

| Document | Description |
|---|---|
| [Project Report](docs/PROJECT_REPORT.md) | Full analysis report with methodology, findings, and business insights |
| [Data Dictionary](docs/DATA_DICTIONARY.md) | Detailed description of all 21 dataset columns |
| [Contributing](CONTRIBUTING.md) | How to contribute to this project |
| [Changelog](CHANGELOG.md) | Version history and release notes |
| [Code of Conduct](CODE_OF_CONDUCT.md) | Community guidelines |
| [License](LICENSE) | MIT License |

## Tech Stack

- Python 3.x
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- joblib

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Author

**Pradeep Karra** — [GitHub](https://github.com/Pradeepkarra1)
