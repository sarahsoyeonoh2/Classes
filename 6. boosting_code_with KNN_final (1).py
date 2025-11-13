# boosting.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# ✅ Check your working directory
print("Current working directory:", os.getcwd())

# -------------------------------------------------------
# import data - dataset must be in the same folder as your python .py code
# -------------------------------------------------------
data = pd.read_csv(r"C:\Users\user\Desktop\강의\Digital Health and Ai\dataset (1).csv")

# ✅ Define features and target
X = data[['ethnicity', 'race', 'maternal_age', 'complications',
          'type', 'prenatal_care', 'first_frequency', 'first_amount',
          'second_frequency', 'second_amount', 'third_frequency', 'third_amount']]

y = data['fas_f']  # <-- change to your actual target column name if different

# ✅ Create dummy variables for categorical features
X = pd.get_dummies(X, columns=['race', 'type', 'ethnicity'], drop_first=True)

# ✅ Split data into training/testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# ✅ Scale data for logistic regression and KNN
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ✅ Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "LightGBM": LGBMClassifier(),
    "CatBoost": CatBoostClassifier(verbose=0)
}

# ✅ Initialize ROC plot
plt.figure(figsize=(12, 6))

# ✅ Train and evaluate models
for name, model in models.items():
    # Use scaled data for Logistic & KNN
    if name in ["Logistic Regression", "KNN (k=5)"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_pred_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_prob = model.predict_proba(X_test)[:, 1]

    # Metrics
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Sensitivity: {sensitivity:.3f}")
    print(f"Specificity: {specificity:.3f}")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print("Confusion Matrix:\n", cm)
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

# ✅ Plot ROC
plt.plot([0, 1], [0, 1], 'k--', label="Chance level (AUC=0.5)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison: Logistic, KNN, and Boosting Models")
plt.legend(loc="lower right")
plt.show()
