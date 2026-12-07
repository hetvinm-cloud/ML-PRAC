# Experiment No. 8
# Random Forest Algorithm using Python

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------
# STEP 1: Load Dataset
# ---------------------------------------------------------

df = pd.read_csv("temps - temps (1).csv")

print("First 5 rows of dataset:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

# ---------------------------------------------------------
# STEP 2: Convert categorical column into numerical values
# ---------------------------------------------------------

df = pd.get_dummies(df, columns=["week"], drop_first=True)

# ---------------------------------------------------------
# STEP 3: Separate input features and target
# ---------------------------------------------------------

X = df.drop("actual", axis=1)
y = df["actual"]

print("\nFeatures:")
print(X.columns)

print("\nTarget:")
print("actual")

# ---------------------------------------------------------
# STEP 4: Split dataset into training and testing data
# ---------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

# ---------------------------------------------------------
# STEP 5: Create Random Forest Regression model
# ---------------------------------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# ---------------------------------------------------------
# STEP 6: Train the model
# ---------------------------------------------------------

model.fit(X_train, y_train)

# ---------------------------------------------------------
# STEP 7: Make predictions
# ---------------------------------------------------------

y_pred = model.predict(X_test)

print("\nPredicted temperatures:")
print(y_pred[:10])

# ---------------------------------------------------------
# STEP 8: Evaluate the model
# ---------------------------------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("------------------------")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# ---------------------------------------------------------
# STEP 9: Predict temperature for the next day
# ---------------------------------------------------------

last_day = df.iloc[[-1]].drop("actual", axis=1)

next_day_prediction = model.predict(last_day)

print("\nPredicted temperature for next day:",
      round(next_day_prediction[0], 2))

# ---------------------------------------------------------
# STEP 10: Feature Importance
# ---------------------------------------------------------

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)

# ---------------------------------------------------------
# STEP 11: Plot Feature Importance
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

importance.head(10).plot(kind="bar")

plt.title("Random Forest Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# STEP 12: Actual vs Predicted Temperature
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Temperature")
plt.ylabel("Predicted Temperature")
plt.title("Actual vs Predicted Temperature")

plt.tight_layout()
plt.show()