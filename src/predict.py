import joblib
import pandas as pd

def predict_churn(input_data):
    model = joblib.load("models/churn_model.pkl")
    df = pd.DataFrame([input_data])
    return model.predict(df)[0]
