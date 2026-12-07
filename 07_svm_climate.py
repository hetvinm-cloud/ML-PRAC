# ==========================================
# SVM FOR CLIMATE CLASSIFICATION
# ==========================================

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# 2. Load Excel Dataset
df = pd.read_csv("climate_svm_binary_dataset.csv")
print("Dataset:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

# 3. Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# 4. Check Class Distribution
print("\nClass Distribution:")
print(df['Climate_Class'].value_counts())

# 5. Select Input Features
X = df[
[
'Temperature_C',
'Humidity_Percent',
'Rainfall_mm',
'Wind_Speed_kmh',
'Pressure_hPa'
]
]

# 6. Select Target
y = df['Climate_Class']

# 7. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.20,
random_state=42,
stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 8. Feature Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 9. Create SVM Classifier
svm_model = SVC(
kernel='rbf',
C=1.0,
gamma='scale'
)

# 10. Train Model
svm_model.fit(X_train_scaled, y_train)
print("\nSVM Model trained successfully.")

# 11. Prediction
y_pred = svm_model.predict(X_test_scaled)
print("\nActual Values:")
print(y_test.values)
print("\nPredicted Values:")
print(y_pred)

# 12. Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)
print("Accuracy Percentage:", accuracy * 100, "%")

# 13. Confusion Matrix
cm = confusion_matrix(
y_test,
y_pred,
labels=['Normal', 'Extreme']
)

print("\nConfusion Matrix:")
print(cm)

# 14. Confusion Matrix Visualization
plt.figure(figsize=(6, 5))

sns.heatmap(
cm,
annot=True,
fmt='d',
cmap='Blues',
xticklabels=['Normal', 'Extreme'],
yticklabels=['Normal', 'Extreme']
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("SVM Confusion Matrix")

plt.show()

# 15. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 16. Data Visualization
plt.figure(figsize=(8, 6))

sns.scatterplot(
data=df,
x='Temperature_C',
y='Humidity_Percent',
hue='Climate_Class',
style='Climate_Class',
s=100
)

plt.title("Temperature vs Humidity")
plt.xlabel("Temperature (°C)")
plt.ylabel("Humidity (%)")
plt.grid(True)

plt.show()

# 17. Support Vectors
print("\nSupport Vectors:")
print(svm_model.support_vectors_)

print("\nNumber of Support Vectors:")
print(len(svm_model.support_vectors_))

# 18. Predict New Weather
new_weather = pd.DataFrame({
'Temperature_C': [38],
'Humidity_Percent': [30],
'Rainfall_mm': [0],
'Wind_Speed_kmh': [23],
'Pressure_hPa': [1005]
})

new_weather_scaled = scaler.transform(new_weather)
prediction = svm_model.predict(new_weather_scaled)
print("\nNew Weather Data:")
print(new_weather)
print("\nPredicted Climate Class:", prediction[0])