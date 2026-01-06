import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(path):
    df = pd.read_csv(path)
    df = df.dropna()

    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = df.drop("Churn", axis=1)

    for col in X.select_dtypes(include="object"):
        X[col] = LabelEncoder().fit_transform(X[col])

    return X, y
