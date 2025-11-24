import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from preprocess import load_and_clean_data  # Assuming you run inside src/

# Path to data
data_path = os.path.join(os.path.dirname(__file__), '../data/air_quality_sample.csv')
df = load_and_clean_data(data_path)

# Split X and y
X = df.drop(columns=['CO(GT)'])
y = df['CO(GT)']

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model
model_path = os.path.join(os.path.dirname(__file__), '../model/air_quality_model.pkl')
joblib.dump(model, model_path)
print("Model trained and saved successfully!")
