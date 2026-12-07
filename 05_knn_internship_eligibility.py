
# ============================================================
# K-Nearest Neighbors (KNN) Classification
# Problem: Student Internship Eligibility Prediction
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report


# ------------------------------------------------------------
# 1. Create Sample Dataset
# ------------------------------------------------------------

data = {
    'Programming': [85, 90, 78, 92, 70,
                    65, 55, 60, 48, 52,
                    75, 58, 88, 45, 80],

    'Aptitude': [80, 88, 75, 90, 72,
                 60, 58, 55, 50, 45,
                 70, 62, 76, 55, 85],

    'Eligible': [1, 1, 1, 1, 1,
                 0, 0, 0, 0, 0,
                 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

print("\n========== DATASET ==========")
print(df)


# ------------------------------------------------------------
# 2. Separate Features and Target
# ------------------------------------------------------------

X = df[['Programming', 'Aptitude']]
y = df['Eligible']


# ------------------------------------------------------------
# 3. Split Dataset into Training and Testing Data
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)


# ------------------------------------------------------------
# 4. Feature Scaling
# ------------------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ------------------------------------------------------------
# 5. Create KNN Model
# ------------------------------------------------------------

k = 3

knn = KNeighborsClassifier(n_neighbors=k)

knn.fit(X_train_scaled, y_train)


# ------------------------------------------------------------
# 6. Predict Test Data
# ------------------------------------------------------------

y_pred = knn.predict(X_test_scaled)


# ------------------------------------------------------------
# 7. Evaluate Model
# ------------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")
print("K Value:", k)
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=['Not Eligible', 'Eligible']
    )
)


# ------------------------------------------------------------
# 8. Predict a New Student
# ------------------------------------------------------------

new_student = [[72, 68]]

new_student_scaled = scaler.transform(new_student)

prediction = knn.predict(new_student_scaled)


print("\n========== NEW STUDENT PREDICTION ==========")
print("Programming Score:", new_student[0][0])
print("Aptitude Score:", new_student[0][1])

if prediction[0] == 1:
    print("Prediction: ELIGIBLE")
else:
    print("Prediction: NOT ELIGIBLE")


# ------------------------------------------------------------
# 9. Find Nearest Neighbors
# ------------------------------------------------------------

distances, indices = knn.kneighbors(new_student_scaled)

print("\n========== NEAREST NEIGHBORS ==========")

print("\nDistances:")
print(distances[0])

print("\nNearest Students:")
print(X_train.iloc[indices[0]])

print("\nClasses of Nearest Students:")
print(y_train.iloc[indices[0]].values)


# ------------------------------------------------------------
# 10. Visualization
# ------------------------------------------------------------

plt.figure(figsize=(8, 6))

# Eligible students
plt.scatter(
    df[df['Eligible'] == 1]['Programming'],
    df[df['Eligible'] == 1]['Aptitude'],
    label='Eligible',
    s=80
)

# Not eligible students
plt.scatter(
    df[df['Eligible'] == 0]['Programming'],
    df[df['Eligible'] == 0]['Aptitude'],
    label='Not Eligible',
    s=80
)

# New student
plt.scatter(
    72,
    68,
    marker='*',
    s=250,
    label='New Student'
)

plt.xlabel('Programming Score')
plt.ylabel('Aptitude Score')
plt.title('KNN - Student Internship Eligibility')
plt.legend()
plt.grid(True)

plt.show()
