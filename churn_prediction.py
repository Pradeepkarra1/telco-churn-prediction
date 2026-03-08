import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import warnings

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score,
    StratifiedKFold,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# =============================================================
# 1. Load Dataset
# =============================================================

data_path = r"C:\Users\mfgdiags1\Downloads\WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(data_path)

print("Dataset Shape:", df.shape)
print(df.head())

# =============================================================
# 2. Data Cleaning
# =============================================================

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Drop customerID — not a useful feature
df = df.drop(columns=["customerID"])

# =============================================================
# 3. Feature Engineering — Encode ALL Categorical Columns
# =============================================================

# Identify categorical columns (object type)
cat_cols = df.select_dtypes(include="object").columns.tolist()

print(f"\nCategorical columns to encode ({len(cat_cols)}):", cat_cols)

# Label-encode each categorical column
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Full feature set (everything except the target)
features = [c for c in df.columns if c != "Churn"]

print(f"Total features used: {len(features)}")
print("Features:", features)

X = df[features]
y = df["Churn"]

# =============================================================
# 4. Train / Test Split
# =============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features (important for SVM & Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =============================================================
# 5. Train & Compare Multiple Models
# =============================================================

models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42),
}

results = {}

for name, mdl in models.items():
    # SVM and Logistic Regression benefit from scaled data
    if name in ("SVM", "Logistic Regression"):
        mdl.fit(X_train_scaled, y_train)
        preds = mdl.predict(X_test_scaled)
    else:
        mdl.fit(X_train, y_train)
        preds = mdl.predict(X_test)

    acc = accuracy_score(y_test, preds)
    results[name] = acc

    print(f"\n{'='*50}")
    print(f"Model: {name}  |  Accuracy: {acc:.4f}")
    print(f"{'='*50}")
    print(classification_report(y_test, preds))

# Determine the best model
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
print(f"\n*** Best Model: {best_model_name} (Accuracy {results[best_model_name]:.4f}) ***")

# =============================================================
# 6. K-Fold Cross-Validation (on the best model)
# =============================================================

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

if best_model_name in ("SVM", "Logistic Regression"):
    cv_scores = cross_val_score(best_model, scaler.transform(X), y, cv=cv, scoring="accuracy")
else:
    cv_scores = cross_val_score(best_model, X, y, cv=cv, scoring="accuracy")

print(f"\n5-Fold Cross-Validation ({best_model_name}):")
print(f"  Individual folds : {np.round(cv_scores, 4)}")
print(f"  Mean Accuracy    : {cv_scores.mean():.4f}")
print(f"  Std Deviation    : {cv_scores.std():.4f}")

# =============================================================
# 7. Hyperparameter Tuning (GridSearchCV on Random Forest)
# =============================================================

print("\nRunning GridSearchCV for Random Forest …")

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=0,
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print(f"Best CV Accuracy: {grid_search.best_score_:.4f}")

tuned_model = grid_search.best_estimator_
tuned_preds = tuned_model.predict(X_test)
tuned_acc = accuracy_score(y_test, tuned_preds)
print(f"Tuned Test Accuracy: {tuned_acc:.4f}")

# Save the tuned model
joblib.dump(tuned_model, "churn_model_tuned.pkl")
print("Tuned model saved as churn_model_tuned.pkl")

# Also save the original best model
joblib.dump(best_model, "churn_model.pkl")
print(f"Best model ({best_model_name}) saved as churn_model.pkl")

# =============================================================
# Visualization Style
# =============================================================

sns.set_style("whitegrid")

# =============================================================
# 8. Churn Distribution
# =============================================================

plt.figure(figsize=(8, 5))
ax = sns.countplot(x="Churn", data=df)
plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status (0 = Stayed, 1 = Churned)")
plt.ylabel("Number of Customers")

for p in ax.patches:
    value = int(p.get_height())
    ax.text(p.get_x() + p.get_width() / 2, value + 20, str(value), ha="center")

plt.tight_layout()
plt.show()

# =============================================================
# 9. Monthly Charges vs Churn
# =============================================================

plt.figure(figsize=(8, 5))
ax = sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
plt.title("Monthly Charges Distribution by Churn")
plt.xlabel("Churn Status")
plt.ylabel("Monthly Charges ($)")

medians = df.groupby("Churn")["MonthlyCharges"].median()
for i, median in enumerate(medians):
    plt.text(i, median + 2, f"Median: {round(median, 2)}", ha="center")

plt.tight_layout()
plt.show()

# =============================================================
# 10. Customer Tenure Distribution
# =============================================================

plt.figure(figsize=(10, 6))
sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True)
plt.title("Customer Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

# =============================================================
# 11. Correlation Heatmap (all numeric features)
# =============================================================

plt.figure(figsize=(14, 10))
corr = df.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()

# =============================================================
# 12. Churn by Contract Type
# =============================================================

# Decode Contract back for readable labels
contract_map = dict(
    zip(
        label_encoders["Contract"].transform(label_encoders["Contract"].classes_),
        label_encoders["Contract"].classes_,
    )
)

plt.figure(figsize=(8, 5))
contract_churn = df.copy()
contract_churn["Contract_Label"] = contract_churn["Contract"].map(contract_map)
ax = sns.countplot(x="Contract_Label", hue="Churn", data=contract_churn)
plt.title("Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.legend(title="Churn", labels=["Stayed", "Churned"])

for p in ax.patches:
    value = int(p.get_height())
    ax.text(p.get_x() + p.get_width() / 2, value + 10, str(value), ha="center", fontsize=9)

plt.tight_layout()
plt.show()

# =============================================================
# 13. Churn by Payment Method
# =============================================================

payment_map = dict(
    zip(
        label_encoders["PaymentMethod"].transform(label_encoders["PaymentMethod"].classes_),
        label_encoders["PaymentMethod"].classes_,
    )
)

plt.figure(figsize=(10, 5))
payment_churn = df.copy()
payment_churn["Payment_Label"] = payment_churn["PaymentMethod"].map(payment_map)
ax = sns.countplot(x="Payment_Label", hue="Churn", data=payment_churn)
plt.title("Churn by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Number of Customers")
plt.xticks(rotation=20, ha="right")
plt.legend(title="Churn", labels=["Stayed", "Churned"])

for p in ax.patches:
    value = int(p.get_height())
    ax.text(p.get_x() + p.get_width() / 2, value + 10, str(value), ha="center", fontsize=9)

plt.tight_layout()
plt.show()

# =============================================================
# 14. Churn by Internet Service
# =============================================================

internet_map = dict(
    zip(
        label_encoders["InternetService"].transform(label_encoders["InternetService"].classes_),
        label_encoders["InternetService"].classes_,
    )
)

plt.figure(figsize=(8, 5))
internet_churn = df.copy()
internet_churn["Internet_Label"] = internet_churn["InternetService"].map(internet_map)
ax = sns.countplot(x="Internet_Label", hue="Churn", data=internet_churn)
plt.title("Churn by Internet Service Type")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")
plt.legend(title="Churn", labels=["Stayed", "Churned"])

for p in ax.patches:
    value = int(p.get_height())
    ax.text(p.get_x() + p.get_width() / 2, value + 10, str(value), ha="center", fontsize=9)

plt.tight_layout()
plt.show()

# =============================================================
# 15. Feature Importance (Tuned Random Forest)
# =============================================================

importance = tuned_model.feature_importances_

feature_importance = pd.DataFrame(
    {"Feature": features, "Importance": importance}
).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 8))
ax = sns.barplot(x="Importance", y="Feature", data=feature_importance)
plt.title("Feature Importance — Tuned Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Feature")

for i, v in enumerate(feature_importance["Importance"]):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center")

plt.tight_layout()
plt.show()

# =============================================================
# 16. Confusion Matrix (Tuned Model)
# =============================================================

plt.figure(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, tuned_preds)
plt.title("Confusion Matrix — Tuned Random Forest")
plt.tight_layout()
plt.show()

# =============================================================
# 17. ROC Curve (All Models)
# =============================================================

fig, ax = plt.subplots(figsize=(8, 6))

for name, mdl in models.items():
    if name in ("SVM", "Logistic Regression"):
        RocCurveDisplay.from_estimator(mdl, X_test_scaled, y_test, ax=ax, name=name)
    else:
        RocCurveDisplay.from_estimator(mdl, X_test, y_test, ax=ax, name=name)

# Also plot tuned RF
RocCurveDisplay.from_estimator(tuned_model, X_test, y_test, ax=ax, name="Tuned RF")

ax.plot([0, 1], [0, 1], "k--", label="Random Chance")
ax.set_title("ROC Curve — All Models")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# =============================================================
# 18. Precision-Recall Curve (All Models)
# =============================================================

fig, ax = plt.subplots(figsize=(8, 6))

for name, mdl in models.items():
    if name in ("SVM", "Logistic Regression"):
        PrecisionRecallDisplay.from_estimator(mdl, X_test_scaled, y_test, ax=ax, name=name)
    else:
        PrecisionRecallDisplay.from_estimator(mdl, X_test, y_test, ax=ax, name=name)

PrecisionRecallDisplay.from_estimator(tuned_model, X_test, y_test, ax=ax, name="Tuned RF")

ax.set_title("Precision-Recall Curve — All Models")
ax.legend(loc="lower left")
plt.tight_layout()
plt.show()

# =============================================================
# 19. Model Accuracy Comparison Bar Chart
# =============================================================

results["Tuned RF"] = tuned_acc

comparison_df = pd.DataFrame(
    {"Model": list(results.keys()), "Accuracy": list(results.values())}
).sort_values(by="Accuracy", ascending=False)

plt.figure(figsize=(10, 5))
ax = sns.barplot(x="Accuracy", y="Model", data=comparison_df, palette="viridis")
plt.title("Model Accuracy Comparison")
plt.xlabel("Accuracy")
plt.ylabel("Model")
plt.xlim(0.5, 1.0)

for i, v in enumerate(comparison_df["Accuracy"]):
    ax.text(v + 0.003, i, f"{v:.4f}", va="center", fontweight="bold")

plt.tight_layout()
plt.show()

# =============================================================
# 20. Predict Multiple New Customers
# =============================================================

print("\n" + "=" * 60)
print("PREDICTIONS FOR NEW CUSTOMERS")
print("=" * 60)

# Create several customer profiles using ALL features
# Build profiles with the same column order as training data
sample_profiles = [
    {"tenure": 5,  "MonthlyCharges": 70,  "TotalCharges": 350},
    {"tenure": 40, "MonthlyCharges": 55,  "TotalCharges": 2200},
    {"tenure": 1,  "MonthlyCharges": 95,  "TotalCharges": 95},
    {"tenure": 72, "MonthlyCharges": 20,  "TotalCharges": 1440},
    {"tenure": 12, "MonthlyCharges": 85,  "TotalCharges": 1020},
]

# For categorical columns, use the mode (most common value) as defaults
cat_defaults = {}
for col in cat_cols:
    cat_defaults[col] = df[col].mode()[0]

# Numeric columns that are not in our sample profiles
num_defaults = {}
for col in features:
    if col not in cat_cols and col not in ("tenure", "MonthlyCharges", "TotalCharges"):
        num_defaults[col] = int(df[col].mode()[0])

for idx, profile in enumerate(sample_profiles, 1):
    row = {**cat_defaults, **num_defaults, **profile}
    new_customer = pd.DataFrame([row])[features]

    prediction = tuned_model.predict(new_customer)
    proba = tuned_model.predict_proba(new_customer)[0]

    status = "LIKELY TO CHURN ⚠️" if prediction[0] == 1 else "LIKELY TO STAY ✅"
    print(
        f"\nCustomer {idx}: tenure={profile['tenure']}mo, "
        f"Monthly=${profile['MonthlyCharges']}, Total=${profile['TotalCharges']}"
    )
    print(f"  → Prediction : {status}")
    print(f"  → Confidence : Stay {proba[0]:.1%}  |  Churn {proba[1]:.1%}")

print("\n✅ All done!")