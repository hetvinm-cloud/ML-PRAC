import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    classification_report
)

# ===============================================================
# Step 1: Load Dataset
# ===============================================================

df = pd.read_csv("climate_heatwave_100 - climate_heatwave_100.csv")

print("First Five Records\n")
print(df.head())

# ===============================================================
# Step 2: Dataset Information
# ===============================================================

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# Remove missing values (if any)
df.dropna(inplace=True)

# ===============================================================
# Step 3: Drop Date Column
# (Date is not required for Logistic Regression)
# ===============================================================

df.drop("Date", axis=1, inplace=True)

# ===============================================================
# Step 4: Encode Categorical Columns
# ===============================================================

encoder = LabelEncoder()

df["City"] = encoder.fit_transform(df["City"])
df["Region"] = encoder.fit_transform(df["Region"])
df["Heatwave"] = encoder.fit_transform(df["Heatwave"])

# ===============================================================
# Step 5: Features and Target
# ===============================================================

X = df.drop("Heatwave", axis=1)
y = df["Heatwave"]

# ===============================================================
# Step 6: Split Dataset
# ===============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=25
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ===============================================================
# Step 7: Train Logistic Regression Model
# ===============================================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# ===============================================================
# Step 8: Predictions
# ===============================================================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

# ===============================================================
# Step 9: Evaluation Metrics
# ===============================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\n===============================")
print("MODEL PERFORMANCE")
print("===============================")

print("Accuracy       :", round(accuracy,4))
print("Precision      :", round(precision,4))
print("Recall         :", round(recall,4))
print("F1-Score       :", round(f1,4))
print("ROC-AUC Score  :", round(roc_auc,4))

# ===============================================================
# Step 10: Confusion Matrix
# ===============================================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)

# ===============================================================
# Step 11: Classification Report
# ===============================================================

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# ===============================================================
# Step 12: ROC Curve
# ===============================================================

fpr, tpr, threshold = roc_curve(y_test, y_prob)

plt.figure(figsize=(8,6))

plt.plot(fpr, tpr, color='blue', linewidth=2,
         label="Logistic Regression (AUC = %.2f)" % roc_auc)

plt.plot([0,1],[0,1],'r--')

plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)

plt.show()

# ===============================================================
# Step 13: Feature Coefficients
# ===============================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_[0]
})

print("\nFeature Coefficients")
print(importance.sort_values(by="Coefficient", ascending=False))

# ===============================================================
# Step 14: Sigmoid Curve with Yes/No Labels
# ===============================================================

import numpy as np

# Decision scores
z = model.decision_function(X_train)

# Actual labels
y_actual = y_train

# Sort for smooth sigmoid curve
z_sorted = np.sort(z)
sigmoid = 1 / (1 + np.exp(-z_sorted))

plt.figure(figsize=(9,6))

# Plot training data
plt.scatter(
    z,
    y_actual,
    color='blue',
    s=50,
    alpha=0.7,
    label='Training Data'
)

# Plot sigmoid curve
plt.plot(
    z_sorted,
    sigmoid,
    color='red',
    linewidth=3,
    label='Sigmoid Curve'
)

# Decision threshold
plt.axhline(0.5, color='green', linestyle='--', label='Threshold = 0.5')
plt.axvline(0, color='black', linestyle='--')

# Change Y-axis labels
plt.yticks([0, 1], ['No', 'Yes'])

plt.xlabel("Decision Function (z)")
plt.ylabel("Heatwave")
plt.title("Sigmoid Curve for Heatwave Prediction")
plt.grid(True)
plt.legend()

plt.show()
