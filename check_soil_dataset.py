
import os

dataset_path = "dataset/soil_images"

soil_types = [
    "Black_Soil",
    "Red_Soil",
    "Alluvial_Soil",
    "Clay_Soil",
    "Sandy_Soil"
]

print("AI SMART AGRICULTURE")
print("SOIL DATASET VERIFICATION")
print("--------------------------------")

total_images = 0

for soil in soil_types:
    folder_path = os.path.join(dataset_path, soil)

    if os.path.exists(folder_path):
        images = [
            file for file in os.listdir(folder_path)
            if file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

        print(soil, ":", len(images), "images")
        total_images += len(images)
    else:
        print(soil, ": Folder not found")

print("--------------------------------")
print("Total images:", total_images)

if total_images >= 5:
    print("Dataset folders checked successfully!")
else:
    print("Please check your soil images.")
