import os
import joblib
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
model_path = os.path.join(PROJECT_ROOT, 'model', 'air_quality_model.pkl')
model = joblib.load(model_path)

def alert_system(input_data):
    prediction = model.predict(input_data)[0]
    
    if prediction <= 1.5:
        return f"Air Quality is Good ✅: CO(GT) = {prediction:.2f}"
    elif prediction <= 2.5:
        return f"Air Quality is Moderate ⚠️: CO(GT) = {prediction:.2f}"
    else:
        return f"Air Quality is Poor ❌: CO(GT) = {prediction:.2f}"
