# ===============================================================
# Experiment: Linear Regression using Agricultural Dataset
# Objective:
# Predict Daily Irrigation Water Requirement (L/day)
# ===============================================================

# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------
# Step 1 : Load Dataset
# ---------------------------------------------------------------

df = pd.read_csv("Sugarcane_Irrigation_Linear_Regression_Dataset - Sugarcane_Irrigation_Linear_Regression_Dataset.csv")
print("First Five Records")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns)

# ---------------------------------------------------------------
# Step 2 : Encode Categorical Variable
# ---------------------------------------------------------------

label_encoder = LabelEncoder()
df["Growth_Stage"] = label_encoder.fit_transform(df["Growth_Stage"])

print("\nDataset After Encoding")
print(df.head())

# ---------------------------------------------------------------
# Step 3 : Define Independent and Dependent Variables
# ---------------------------------------------------------------

X = df.drop("Daily_Irrigation_Requirement(L/day)", axis=1)
y = df["Daily_Irrigation_Requirement(L/day)"]

print("\nIndependent Variables")
print(X.head())

print("\nDependent Variable")
print(y.head())

# ---------------------------------------------------------------
# Step 4 : Split Dataset
# ---------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ---------------------------------------------------------------
# Step 5 : Train Linear Regression Model
# ---------------------------------------------------------------

model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------------------------------------------
# Step 6 : Display Regression Equation
# ---------------------------------------------------------------

print("\nIntercept")
print(model.intercept_)

print("\nRegression Coefficients")

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print(coefficients)

# ---------------------------------------------------------------
# Step 7 : Predict Test Data
# ---------------------------------------------------------------

y_pred = model.predict(X_test)

# ---------------------------------------------------------------
# Step 8 : Model Evaluation
# ---------------------------------------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n==============================")
print("Model Evaluation")
print("==============================")
print("Mean Absolute Error (MAE):", round(mae, 3))
print("Mean Squared Error (MSE):", round(mse, 3))
print("Root Mean Squared Error (RMSE):", round(rmse, 3))
print("R² Score:", round(r2, 3))

# ---------------------------------------------------------------
# Step 9 : Actual vs Predicted Values
# ---------------------------------------------------------------

comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nActual vs Predicted")
print(comparison.head(10))

# ---------------------------------------------------------------
# Step 10 : Actual vs Predicted Plot with Reference Line
# ---------------------------------------------------------------

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred, color="blue", label="Predicted Values")

# Draw perfect prediction line
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())

plt.plot([min_val, max_val],
         [min_val, max_val],
         color="red",
         linewidth=3,
         label="Ideal Line")

plt.xlabel("Actual Irrigation Requirement")
plt.ylabel("Predicted Irrigation Requirement")
plt.title("Actual vs Predicted Irrigation Requirement")
plt.legend()
plt.grid(True)
plt.show()
# ---------------------------------------------------------------
# Step 11 : Residual Plot
# ---------------------------------------------------------------

residual = y_test - y_pred

plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residual, color="green")
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Values")
plt.ylabel("Residual Error")
plt.title("Residual Plot")
plt.grid(True)
plt.show()

# ---------------------------------------------------------------
# Step 12 : Predict Irrigation Requirement for New Data
# ---------------------------------------------------------------

# New Farm Data
# Soil Moisture
# Temperature
# Humidity
# Rainfall
# Growth Stage (Encoded)
# Evapotranspiration

new_data = [[45, 32, 70, 8, 2, 5.5]]

prediction = model.predict(new_data)

print("\n===================================")
print("Predicted Irrigation Requirement")
print("===================================")
print(round(prediction[0], 2), "L/day")

