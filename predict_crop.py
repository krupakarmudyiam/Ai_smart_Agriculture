import joblib
import pandas as pd
import os
project_folder = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(
    project_folder,
    "models",
    "crop_recommendation_model.pkl"
)
model = joblib.load(model_path)
soil_type = input("Enter soil type: ")
N = float(input("Enter Nitrogen value: "))
P = float(input("Enter Phosphorus value: "))
K = float(input("Enter Potassium value: "))
temperature = float(input("Enter temperature: "))
humidity = float(input("Enter humidity: "))
ph = float(input("Enter soil pH: "))
rainfall = float(input("Enter rainfall: "))
season = input("Enter season: ")
input_data = pd.DataFrame([{
    "soil_type": soil_type,
    "N": N,
    "P": P,
    "K": K,
    "temperature": temperature,
    "humidity": humidity,
    "ph": ph,
    "rainfall": rainfall,
    "season": season
}])
prediction = model.predict(input_data)

print("\n------------------------------")
print("CROP RECOMMENDATION RESULT")
print("------------------------------")
print("Recommended crop:", prediction[0])
