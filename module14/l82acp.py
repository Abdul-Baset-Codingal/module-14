# Housing Rent Prediction Activity

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# Load dataset (download from Kaggle: House Rent Prediction Dataset)
df = pd.read_csv("House_Rent_Dataset.csv")

# Show first rows
print("First 5 rows of data:")
print(df.head())

# Basic info
print("\nDataset Info:")
print(df.info())

# Handle missing values
df = df.dropna()

# Convert categorical columns into numbers
df = pd.get_dummies(df, drop_first=True)

# Quick visualization
plt.hist(df["Rent"], bins=30, color="skyblue", edgecolor="black")
plt.title("Distribution of Rent")
plt.xlabel("Rent")
plt.ylabel("Count")
plt.show()

plt.scatter(df["BHK"], df["Rent"], alpha=0.5)
plt.title("Rent vs BHK")
plt.xlabel("BHK")
plt.ylabel("Rent")
plt.show()

# Split features and target
X = df.drop("Rent", axis=1)
y = df["Rent"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("\nLinear Regression Results:")
print("R² Score:", r2_score(y_test, y_pred_lr))
print("MAE:", mean_absolute_error(y_test, y_pred_lr))

# Train Random Forest
rf = RandomForestRegressor(random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest Results:")
print("R² Score:", r2_score(y_test, y_pred_rf))
print("MAE:", mean_absolute_error(y_test, y_pred_rf))

# Conclusion
print("\nActivity Tasks for Students:")
print("1. Explore the dataset and describe it in your own words.")
print("2. Explain the rent distribution you see in the plots.")
print("3. Compare Linear Regression and Random Forest results.")
print("4. Answer: Which features do you think affect rent the most?")
print("5. Write your conclusion: Which model performed better and why?")
