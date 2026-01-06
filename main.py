from src.preprocess import preprocess_data
from src.train import train_model
from src.explain import explain_model

X, y = preprocess_data("data/churn.csv")
accuracy, model, X_train = train_model(X, y)

print(f"✅ Model Accuracy: {accuracy:.2f}")
explain_model(model, X_train)
