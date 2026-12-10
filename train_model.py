
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

print("Dataset Preview:")
print(df.head())

# Separate features and target
X = df.drop("species", axis=1)
y = df["species"]

print("\nDataset shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

# NumPy operations
print("\nFeature averages:")
print(np.mean(X.to_numpy(), axis=0))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create ML pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=200))
])

# Train model
model.fit(X_train, y_train)

print("\nModel training completed!")

# Test model
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names,
    output_dict=True
)

matrix = confusion_matrix(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("\nConfusion Matrix:")
print(matrix)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))

# Create models folder
os.makedirs("models", exist_ok=True)

# Save trained model
joblib.dump(model, "models/iris_model.pkl")

# Save class names
joblib.dump(
    iris.target_names,
    "models/class_names.pkl"
)

# Save evaluation metrics
metrics = {
    "accuracy": round(float(accuracy) * 100, 2),
    "precision": round(float(report["macro avg"]["precision"]) * 100, 2),
    "recall": round(float(report["macro avg"]["recall"]) * 100, 2),
    "f1_score": round(float(report["macro avg"]["f1-score"]) * 100, 2),
    "total_samples": int(len(X)),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "algorithm": "Logistic Regression"
}

with open("models/model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nModel, class names and metrics saved successfully!")
