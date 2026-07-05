# ==========================================
# AI Healthcare Monitoring System
# Model Training Script
# ==========================================

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("../datasets/heart.csv")

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Models...\n")

# -------------------------------
# Logistic Regression
# -------------------------------
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)

print(f"Logistic Regression Accuracy : {lr_acc:.4f}")

# -------------------------------
# Decision Tree
# -------------------------------
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)

print(f"Decision Tree Accuracy       : {dt_acc:.4f}")

# -------------------------------
# Random Forest
# -------------------------------
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

print(f"Random Forest Accuracy       : {rf_acc:.4f}")

# -------------------------------
# Find Best Model
# -------------------------------

best_model = rf
best_accuracy = rf_acc
best_name = "Random Forest"

if lr_acc > best_accuracy:
    best_accuracy = lr_acc
    best_model = lr
    best_name = "Logistic Regression"

if dt_acc > best_accuracy:
    best_accuracy = dt_acc
    best_model = dt
    best_name = "Decision Tree"

print("\n--------------------------------")
print(f"Best Model : {best_name}")
print(f"Accuracy   : {best_accuracy:.4f}")
print("--------------------------------")

# Save Best Model
joblib.dump(best_model, "models/heart_model.pkl")

print("\nModel saved successfully!")