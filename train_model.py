import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# Load dataset
df = pd.read_csv("data.csv")

# Create label (High = 1, Low = 0)
df["high_salary"] = df["salary"].apply(lambda x: 1 if x >= 50000 else 0)

# Features (inputs) and target (output)
X = df[["age", "experience"]]
y = df["high_salary"]

# Split dataset (Train 80%, Test 20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions on test data
y_pred = model.predict(X_test)

# Show predictions vs actual
print("=== Predictions vs Actual ===")
for i in range(len(y_pred)):
    print(f"Predicted: {y_pred[i]} | Actual: {y_test.values[i]}")

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Test with custom input
test_pred = model.predict([[29, 4]])
print("\nTest Prediction (Age=29, Exp=4):", 
      "High Salary 💰" if test_pred[0] == 1 else "Low Salary")

# Save model
joblib.dump(model, "model.pkl")
print("\nModel saved as model.pkl")