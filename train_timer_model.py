import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import joblib

# --- 1. Load your NEW dataset ---
try:
    df = pd.read_csv("milk_spoilage_dataset.csv")
    print("New 'milk_spoilage_dataset.csv' loaded successfully!")
except FileNotFoundError:
    print("Error: 'milk_spoilage_dataset.csv' not found.")
    print("Make sure it's in the same folder as this script.")
    exit()


# --- 2. Define your Features (X) and Target (y) ---
# Features are the same, but the target is new
features = ['pH', 'Temprature', 'Odor']
target = 'Hours_to_Spoilage' # <-- This is our new target

X = df[features]
y = df[target]

print(f"Features (X) are: {features}")
print(f"Target (y) is: {target}")


# --- 3. Create and Train the Regression Model ---
# We use 'DecisionTreeRegressor' because we are predicting a number
model = DecisionTreeRegressor(random_state=42)

# Train the model
model.fit(X, y)

print("---------------------------")
print("✅ Countdown Model training complete!")
print("---------------------------")


# --- 4. Save the Trained Countdown Model ---
model_filename = 'milk_timer_model.joblib'
joblib.dump(model, model_filename)

print(f"✅ New countdown model saved to: {model_filename}")