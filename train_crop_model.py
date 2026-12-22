import pandas as pd
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
project_folder = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(
    project_folder,
    "dataset",
    "agriculture_data.csv"
)
data = pd.read_csv(data_path)
features = [
    "soil_type",
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
    "season"
]
X = data[features]
y = data["crop"]
preprocessor = ColumnTransformer(
    transformers=[
        ("soil_season",
         OneHotEncoder(handle_unknown="ignore"),
         ["soil_type", "season"])
    ],
    remainder="passthrough"
)
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])
model.fit(X, y)
models_folder = os.path.join(project_folder, "models")
os.makedirs(models_folder, exist_ok=True)
model_path = os.path.join(
    models_folder,
    "crop_recommendation_model.pkl"
)

joblib.dump(model, model_path)

print("Crop recommendation model trained successfully!")
print("Available crops:", list(model.classes_))
print("Total training records:", len(data))
print("Model saved at:", model_path)
