
import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Create models folder
os.makedirs("models", exist_ok=True)

# Sample training data
data = {
    "soil_type": [
        "Alluvial", "Black", "Clay", "Red", "Sandy",
        "Alluvial", "Black", "Clay", "Red", "Sandy",
        "Alluvial", "Black", "Clay", "Red", "Sandy"
    ],
    "N": [90, 60, 50, 40, 30, 85, 65, 55, 45, 35, 95, 70, 52, 42, 32],
    "P": [42, 40, 35, 30, 25, 45, 38, 32, 28, 22, 40, 42, 36, 31, 26],
    "K": [43, 50, 45, 35, 30, 40, 48, 42, 33, 28, 45, 52, 47, 36, 32],
    "temperature": [25, 28, 24, 27, 30, 26, 29, 23, 28, 31, 24, 27, 25, 26, 29],
    "humidity": [75, 65, 80, 60, 50, 78, 68, 82, 62, 52, 73, 66, 79, 58, 48],
    "ph": [6.5, 7.2, 6.8, 6.0, 6.3, 6.4, 7.0, 6.7, 6.1, 6.2, 6.6, 7.1, 6.9, 5.9, 6.4],
    "rainfall": [100, 90, 120, 85, 60, 110, 95, 125, 80, 65, 105, 92, 115, 88, 62],
    "season": [
        "Kharif", "Kharif", "Rabi", "Rabi", "Summer",
        "Kharif", "Rabi", "Kharif", "Rabi", "Summer",
        "Kharif", "Winter", "Rabi", "Winter", "Summer"
    ],
    "crop": [
        "Rice", "Cotton", "Wheat", "Groundnut", "Millet",
        "Rice", "Cotton", "Rice", "Groundnut", "Millet",
        "Rice", "Cotton", "Wheat", "Groundnut", "Millet"
    ]
}

df = pd.DataFrame(data)

# Input features
features = [
    "soil_type", "N", "P", "K",
    "temperature", "humidity", "ph",
    "rainfall", "season"
]

X = df[features]
y = df["crop"]

# Preprocessing
categorical_features = ["soil_type", "season"]

numeric_features = [
    "N", "P", "K",
    "temperature", "humidity",
    "ph", "rainfall"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
        ("numeric", StandardScaler(), numeric_features)
    ]
)

# Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# Train model
model.fit(X, y)

# Save model
model_path = os.path.join(
    "models",
    "Crop recommendation model.pkl"
)

joblib.dump(model, model_path)

print("Crop recommendation model trained successfully!")
print("Saved at:", os.path.abspath(model_path))
