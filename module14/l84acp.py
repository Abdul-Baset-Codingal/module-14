# Penguin Species Classification Project

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
df = pd.read_csv("penguins_size.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# 2. Handle missing values
df = df.dropna()

# 3. Encode categorical columns
le = LabelEncoder()
df["species"] = le.fit_transform(df["species"])
df["island"] = le.fit_transform(df["island"])
df["sex"] = le.fit_transform(df["sex"])

print("\nAfter Encoding:")
print(df.head())

# 4. Visualization
plt.figure(figsize=(6,4))
sns.countplot(x="species", data=df)
plt.title("Count of Penguin Species")
plt.show()

sns.scatterplot(x="culmen_length_mm", y="culmen_depth_mm", hue="species", data=df)
plt.title("Culmen Length vs Depth by Species")
plt.show()

sns.boxplot(x="species", y="flipper_length_mm", data=df)
plt.title("Flipper Length Distribution by Species")
plt.show()

# 5. Features and Target
X = df.drop("species", axis=1)
y = df["species"]

# 6. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7. Logistic Regression Model
lr = LogisticRegression(max_iter=200)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("\nLogistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# 8. Random Forest Model
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# 9. Confusion Matrix
cm = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 10. Student Tasks
print("\nCapstone Project Tasks:")
print("1. Clean and explore the dataset.")
print("2. Visualize key relationships (culmen length, flipper length, etc.).")
print("3. Build Logistic Regression and Random Forest models.")
print("4. Compare which model performs better.")
print("5. Write a short conclusion: Which features best separate penguin species?")
