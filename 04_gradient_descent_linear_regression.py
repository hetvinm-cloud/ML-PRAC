import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ===============================================================
# Step 1 : Load Dataset
# ===============================================================

df = pd.read_csv("agriculture_irrigation_100 - agriculture_irrigation_100.csv")

print("First Five Records\n")
print(df.head())

# ===============================================================
# Step 2 : Dataset Information
# ===============================================================

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

df.dropna(inplace=True)

# ===============================================================
# Step 3 : Remove Unnecessary Columns
# ===============================================================

df.drop(["FarmID","Farmer"], axis=1, inplace=True)

# ===============================================================
# Step 4 : Encode Categorical Columns
# ===============================================================

df["CropStage"] = df["CropStage"].astype("category").cat.codes
df["WaterLevel"] = df["WaterLevel"].astype("category").cat.codes
df["IrrigationToday"] = df["IrrigationToday"].astype("category").cat.codes

# ===============================================================
# Step 5 : Select Feature and Target
# ===============================================================

X = df["SoilMoisture"].values
y = df["Yield_q_per_acre"].values

# ===============================================================
# Step 6 : Normalize Feature
# ===============================================================

X = (X - X.mean()) / X.std()

# ===============================================================
# Step 7 : Initialize Parameters
# ===============================================================

m = len(X)

theta0 = 0
theta1 = 0

learning_rate = 0.01
iterations = 1000

cost_history = []

# ===============================================================
# Step 8 : Gradient Descent
# ===============================================================

for i in range(iterations):

    y_pred = theta0 + theta1 * X

    cost = (1/(2*m))*np.sum((y_pred-y)**2)

    cost_history.append(cost)

    d_theta0 = (1/m)*np.sum(y_pred-y)

    d_theta1 = (1/m)*np.sum((y_pred-y)*X)

    theta0 = theta0-learning_rate*d_theta0
    theta1 = theta1-learning_rate*d_theta1

print("\nTheta0 =",theta0)
print("Theta1 =",theta1)

# ===============================================================
# Step 9 : Prediction
# ===============================================================

predictions = theta0 + theta1*X

# ===============================================================
# Step 10 : Mean Squared Error
# ===============================================================

mse = np.mean((predictions-y)**2)

print("\nMean Squared Error =",round(mse,4))

# ===============================================================
# Step 11 : Regression Line
# ===============================================================

plt.figure(figsize=(8,6))

plt.scatter(X,y,color='blue')

plt.plot(X,predictions,color='red')

plt.title("Linear Regression using Gradient Descent")

plt.xlabel("Normalized Soil Moisture")

plt.ylabel("Yield per Acre")

plt.grid(True)

plt.show()

# ===============================================================
# Step 12 : Cost Function Graph
# ===============================================================

plt.figure(figsize=(8,6))

plt.plot(cost_history,color='green')

plt.title("Cost Function vs Iterations")

plt.xlabel("Iterations")

plt.ylabel("Cost")

plt.grid(True)

plt.show()