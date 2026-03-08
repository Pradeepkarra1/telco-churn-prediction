# Contributing to Telco Customer Churn Prediction

Thank you for your interest in contributing! Here's how you can help.

## How to Contribute

### Reporting Issues

- Use the [Issues](https://github.com/Pradeepkarra1/telco-churn-prediction/issues) tab
- Describe the problem clearly with steps to reproduce
- Include your Python version and OS

### Suggesting Enhancements

- Open an issue with the `enhancement` label
- Describe the feature and its use case

### Submitting Pull Requests

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Make your changes and commit: `git commit -m "Add your feature"`
4. Push to your fork: `git push origin feature/your-feature-name`
5. Open a Pull Request against `main`

## Development Setup

```bash
# Clone the repo
git clone https://github.com/Pradeepkarra1/telco-churn-prediction.git
cd telco-churn-prediction

# Create a virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

## Code Style

- Follow PEP 8 guidelines
- Use descriptive variable names
- Add comments for complex logic
- Keep functions focused and modular

## Ideas for Contributions

- Add new ML models (XGBoost, LightGBM, Neural Networks)
- Implement SMOTE for handling class imbalance
- Add a Streamlit or Flask web dashboard
- Improve feature engineering with interaction features
- Add unit tests
