import joblib
import pandas as pd

# --- 1. Load the trained "brain" ---
model_filename = 'milk_model.joblib'
try:
    model = joblib.load(model_filename)
    print(f"Model '{model_filename}' loaded successfully!")
except FileNotFoundError:
    print(f"Error: Model file '{model_filename}' not found.")
    print("Please run the 'train_model.py' script first to create it.")
    exit()

# --- 2. Define a new milk sample ---
# Let's pretend we have a 'medium' quality sample
# This is the data that will come from your Arduino
new_sample_data = {
    'pH': 6.7,
    'Temprature': 45.0,
    'Odor': 0  # 0 = "no bad odor"
}
print(f"\nPredicting for new sample: {new_sample_data}")

# --- 3. Format the data for the model ---
# The model expects the data in the same format it was trained on.
# We use a pandas DataFrame for this, just like in training.
# [new_sample_data] makes it a list with one item
new_sample_df = pd.DataFrame([new_sample_data])

# --- 4. Make the prediction ---
prediction = model.predict(new_sample_df)

# The 'prediction' will be an array, e.g., ['medium']
# We take the first item from it.
predicted_grade = prediction[0]

print("---------------------------")
print(f"Predicted Milk Grade: {predicted_grade}")
print("---------------------------")

# --- Let's try another one! ---
# A sample that is probably 'low' grade
bad_sample_data = {
    'pH': 4.5,
    'Temprature': 60.0,
    'Odor': 1  # 1 = "bad odor"
}
print(f"\nPredicting for bad sample: {bad_sample_data}")

bad_sample_df = pd.DataFrame([bad_sample_data])
bad_prediction = model.predict(bad_sample_df)
print(f"Predicted Milk Grade: {bad_prediction[0]}")