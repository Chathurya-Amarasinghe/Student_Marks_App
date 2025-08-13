# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
data = pd.read_csv("student-mat.csv", sep=';')

# Convert grades and features to the format we want
# Assuming grades are out of 20, scale to 100
data["G1"] = data["G1"] * 5
data["G2"] = data["G2"] * 5
data["studytime"] = data["studytime"] * 1  # daily study in hours
data["absences"] = data["absences"] / data["absences"].max() * 100  # percentage

# Features: first two terms
X = data[["G1", "G2", "studytime", "absences"]]
y = data["G3"] * 5  # final grade scaled to 100

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save the model
joblib.dump(model, "model.pkl")

print("Model trained and saved successfully!")
