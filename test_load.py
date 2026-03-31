import joblib

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

print("Model loaded:", type(model))
print("Scaler loaded:", type(scaler))