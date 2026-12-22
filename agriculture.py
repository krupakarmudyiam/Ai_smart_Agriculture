
import csv
import os

# Get the main project folder
project_folder = os.path.dirname(os.path.abspath(__file__))

# Create dataset folder
dataset_folder = os.path.join(project_folder, "dataset")
os.makedirs(dataset_folder, exist_ok=True)

# CSV file path
file_path = os.path.join(dataset_folder, "agriculture_data.csv")

# Column names
columns = [
    "soil_type", "N", "P", "K",
    "temperature", "humidity", "ph",
    "rainfall", "season", "crop"
]

# Agricultural records
data = [
    ["Red", 90, 42, 43, 20.87, 82, 6.502, 202.9355, "Kharif", "Rice"],
    ["Black", 85, 58, 41, 21.77, 80.31, 7.03, 226.655, "Kharif", "Rice"],
    ["Clay", 60, 55, 44, 23.00, 82.32, 7.84, 263.964, "Kharif", "Rice"],
    ["Alluvial", 74, 35, 40, 26.49, 80.153, 6.98, 242.864, "Kharif", "Rice"],
    ["Sandy", 78, 42, 42, 20.13, 81.604, 7.62, 262.717, "Kharif", "Rice"]
]

# Write data into CSV file
with open(file_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(columns)
    writer.writerows(data)

print("Agriculture dataset created successfully!")
print("Total records:", len(data))
print("Saved at:", file_path)
