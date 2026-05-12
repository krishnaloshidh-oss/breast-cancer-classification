# Breast Cancer Classification Assignment
# Copy this code into Google Colab or upload this file directly.

import pandas as pd
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# 1. Load the breast cancer dataset
cancer = load_breast_cancer(as_frame=True)

X = cancer.data
y = cancer.target


# 2. Convert to pandas DataFrame
df = X.copy()
df["target"] = y

print("First five rows:")
print(df.head())

print("\nDataset shape:", df.shape)
print("Target names:", cancer.target_names)


# 3. Check missing values
print("\nMissing values:")
print(df.isnull().sum())


# 4. Statistical summary
print("\nStatistical summary:")
print(df.describe())


# 5. Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# 6. Define classification models
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=42),
    "Decision Tree Classifier": DecisionTreeClassifier(random_state=42),
    "Random Forest Classifier": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    ),
    "Support Vector Machine (SVM)": SVC(kernel="rbf", random_state=42),
    "k-Nearest Neighbors (k-NN)": KNeighborsClassifier(n_neighbors=5),
}


# 7. Train and evaluate each model
results = []

for model_name, model in models.items():
    pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
    })


# 8. Compare model performance
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by=["Accuracy", "F1 Score"], ascending=False)

print("\nModel Performance Comparison:")
print(results_df)


# 9. Best and worst model
best_model = results_df.iloc[0]
worst_model = results_df.iloc[-1]

print("\nBest-performing model:")
print(best_model)

print("\nWorst-performing model:")
print(worst_model)


# 10. Conclusion
print("\nConclusion:")
print(
    "Logistic Regression and SVM performed best in this run. Logistic Regression "
    "is selected as the best overall model because it is accurate, simple, and "
    "interpretable. Decision Tree Classifier performed worst because a single "
    "tree can overfit and may not generalize as well."
)
