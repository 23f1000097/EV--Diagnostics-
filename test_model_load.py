from keras.models import load_model

print("Loading model...")

model = load_model("hazard_model.keras")

print("\nModel loaded successfully!")
print("Model summary:\n")
model.summary()

