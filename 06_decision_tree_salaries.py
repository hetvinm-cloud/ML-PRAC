# ============================================================
# EXPERIMENT: DECISION TREE USING PYTHON
# Dataset: Salaries
# ============================================================

# 1. Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# 2. Load Dataset
# ============================================================

df = pd.read_csv("salaries.csv")

print("First 5 rows of the dataset:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

# ============================================================
# 3. Check Missing Values
# ============================================================

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================================
# 4. Select Required Features
# ============================================================

data = df[
    ['company', 'job', 'degree', 'salary_more_then_100k']
].copy()

# ============================================================
# 5. Convert Categorical Data into Numerical Data
# ============================================================

# Company
company_mapping = {
    'google': 0,
    'abc pharma': 1,
    'facebook': 2
}

data['company'] = data['company'].map(company_mapping)

# Job
job_mapping = {
    'sales executive': 0,
    'business manager': 1,
    'computer programmer': 2
}

data['job'] = data['job'].map(job_mapping)

# Degree
degree_mapping = {
    'bachelors': 0,
    'masters': 1
}

data['degree'] = data['degree'].map(degree_mapping)

# ============================================================
# 6. Display Preprocessed Dataset
# ============================================================

print("\nPreprocessed Dataset:")
print(data)

print("\nMissing Values After Preprocessing:")
print(data.isnull().sum())

# ============================================================
# 7. Separate Input Features and Target
# ============================================================

X = data.drop('salary_more_then_100k', axis=1)
y = data['salary_more_then_100k']

print("\nInput Features:")
print(X.columns)

print("\nTarget:")
print("salary_more_then_100k")

# ============================================================
# 8. Split Dataset into Training and Testing Data
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Size:", X_train.shape)
print("Testing Data Size:", X_test.shape)

# ============================================================
# 9. Create Decision Tree Classifier
# ============================================================

model = DecisionTreeClassifier(
    criterion='gini',
    random_state=42
)

# ============================================================
# 10. Train the Decision Tree Model
# ============================================================

model.fit(X_train, y_train)

print("\nDecision Tree Model Trained Successfully!")

# ============================================================
# 11. Make Predictions on Test Data
# ============================================================

y_pred = model.predict(X_test)

print("\nPredicted Values:")
print(y_pred)

# ============================================================
# 12. Calculate Accuracy
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

print("Accuracy Percentage:")
print(accuracy * 100, "%")

# ============================================================
# 13. Calculate Precision
# ============================================================

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

print("\nPrecision:")
print(precision)

# ============================================================
# 14. Confusion Matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# ============================================================
# 15. Display Confusion Matrix Graphically
# ============================================================

plt.figure(figsize=(6, 5))

plt.imshow(cm)

plt.title("Confusion Matrix - Salaries Decision Tree")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(
    [0, 1],
    ['Salary <= 100K', 'Salary > 100K']
)

plt.yticks(
    [0, 1],
    ['Salary <= 100K', 'Salary > 100K']
)

plt.colorbar()

# Display values inside the matrix
for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            cm[i, j],
            ha='center',
            va='center'
        )

plt.show()

# ============================================================
# 16. Classification Report
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            'Salary <= 100K',
            'Salary > 100K'
        ],
        zero_division=0
    )
)

# ============================================================
# 17. Visualize Decision Tree
# ============================================================

plt.figure(figsize=(20, 12))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=[
        'Salary <= 100K',
        'Salary > 100K'
    ],
    filled=True,
    rounded=True
)

plt.title("Decision Tree for Salaries Dataset")

plt.show()

# ============================================================
# 18. Classify a New Sample
# ============================================================

# Example:
# Company = Google
# Job = Business Manager
# Degree = Masters

new_sample = [[
    0,  # Google
    1,  # Business Manager
    1   # Masters
]]

prediction = model.predict(new_sample)

print("\nNew Employee Details:")
print(new_sample)

if prediction[0] == 1:
    print("Predicted Result: Salary is more than 100K")
else:
    print("Predicted Result: Salary is not more than 100K")

# ============================================================
# 19. Display Prediction Probability
# ============================================================

probability = model.predict_proba(new_sample)

print("\nPrediction Probability:")
print("Salary <= 100K:", probability[0][0])
print("Salary > 100K:", probability[0][1])