
import csv
import os

project_folder = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(
    project_folder,
    "dataset",
    "agriculture_data.csv"
)

if os.path.exists(file_path):

    with open(file_path, "r", newline="") as file:
        reader = csv.reader(file)

        for row in reader:
            print(row)

    print("\nAgriculture dataset loaded successfully!")

else:
    print("Agriculture CSV file not found!")

