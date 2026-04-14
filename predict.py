import joblib

# Load model
model = joblib.load("model.pkl")

# User input
age = int(input("Enter age: "))
exp = int(input("Enter experience: "))

# Prediction
pred = model.predict([[age, exp]])

if pred[0] == 1:
    print("High Salary 💰")
else:
    print("Low Salary")