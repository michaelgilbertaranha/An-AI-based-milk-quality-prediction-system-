import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib  # <--- IMPORT THIS

# --- 1. Load your dataset ---
try:
    df = pd.read_csv("milknew.csv")
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: 'milknew.csv' not found. Make sure it's in the same folder.")
    exit()

# --- 2. Define your Features (X) and Target (y) ---
features = ['pH', 'Temprature', 'Odor']
target = 'Grade'

X = df[features]
y = df[target]

print(f"Features (X) are: {features}")
print(f"Target (y) is: {target}")

# --- 3. Create and Train the Model ---
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

print("Model training complete!")

# --- 4. NEW STEP: Save the Trained Model to a File ---
model_filename = 'milk_model.joblib'
joblib.dump(model, model_filename)

print(f"---------------------------")
print(f"✅ Model saved to: {model_filename}")
print(f"---------------------------")