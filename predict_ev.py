import numpy as np
import json
import joblib
from keras.models import load_model   # Keras v3 loader (TF 2.20+)

# -----------------------------
# LOAD MODEL + SCALER + FEATURES
# -----------------------------
MODEL_PATH = "hazard_model.keras"     # << NEW KERAS V3 MODEL
SCALER_PATH = "scaler.pkl"
FEATURE_PATH = "input_features.json"

print("Loading model...")
model = load_model(MODEL_PATH)
print("Model Loaded Successfully!")

print("Loading scaler...")
scaler = joblib.load(SCALER_PATH)

print("Loading feature order...")
with open(FEATURE_PATH, "r") as f:
    feature_order = json.load(f)

print("Model, Scaler & Feature List Loaded Successfully!\n")

# -----------------------------
# FUNCTION TO TAKE MANUAL INPUT
# -----------------------------
def get_user_input():
    values = []

    print("\nEnter the following input parameters:")
    for feature in feature_order:
        val = float(input(f"{feature}: "))
        values.append(val)

    return np.array(values).reshape(1, -1)

# -----------------------------
# MAIN PREDICTION FUNCTION
# -----------------------------
def predict_values():
    user_input = get_user_input()

    # Scale input
    scaled_input = scaler.transform(user_input)

    # Reshape for LSTM (samples, time steps, features)
    lstm_input = scaled_input.reshape(1, 1, scaled_input.shape[1])

    # Predict
    pred = model.predict(lstm_input)[0]

    # Outputs in same order as your training script
    outputs = ["RUL", "Failure_Probability", "TTF", "Component_Health_Score"]

    print("\n=== PREDICTION RESULT ===")
    for name, value in zip(outputs, pred):
        print(f"{name}: {value:.4f}")

# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    predict_values()

#   command to run python predict_ev.py --file sample_input.json
