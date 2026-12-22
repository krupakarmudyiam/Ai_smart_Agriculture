
import pandas as pd
import os

project_folder = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(
    project_folder,
    "dataset",
    "agriculture_data.csv"
)

data = pd.read_csv(file_path)

print("\nAGRICULTURE DATASET")
print("--------------------------")

print(data)

print("\nDataset Information:")
print("Number of rows:", len(data))
print("Number of columns:", len(data.columns))

print("\nColumn Names:")
print(data.columns.tolist())

print("\nMissing Values:")
print(data.isnull().sum())
