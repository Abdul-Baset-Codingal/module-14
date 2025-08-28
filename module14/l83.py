# Weather Data Visualization Activity

import pandas as pd
import matplotlib.pyplot as plt

# Sample dataset (create or replace with real data)
data = {
    "Date": pd.date_range(start="2023-01-01", periods=10, freq="D"),
    "Temperature": [22, 24, 19, 23, 25, 21, 20, 26, 27, 23],
    "Humidity": [65, 60, 72, 68, 70, 75, 80, 62, 58, 66],
    "Rainfall": [0, 2, 5, 0, 1, 7, 10, 0, 0, 3]
}

df = pd.DataFrame(data)

# Show first rows
print("Weather Data:\n")
print(df)

# Line chart - Temperature over time
plt.plot(df["Date"], df["Temperature"], marker="o", color="red")
plt.title("Temperature Over Time")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.xticks(rotation=45)
plt.grid(True)
plt.show()

# Bar chart - Rainfall
plt.bar(df["Date"], df["Rainfall"], color="blue")
plt.title("Daily Rainfall")
plt.xlabel("Date")
plt.ylabel("Rainfall (mm)")
plt.xticks(rotation=45)
plt.show()

# Scatter plot - Humidity vs Temperature
plt.scatter(df["Humidity"], df["Temperature"], color="green")
plt.title("Humidity vs Temperature")
plt.xlabel("Humidity (%)")
plt.ylabel("Temperature (°C)")
plt.show()

# Student Tasks
print("\nActivity Tasks for Students:")
print("1. Describe the temperature trend you observe in the line chart.")
print("2. Which days had the highest rainfall? Do they match with high humidity?")
print("3. What relationship do you notice between humidity and temperature?")
print("4. Try replacing the dataset with real weather data from your city.")
