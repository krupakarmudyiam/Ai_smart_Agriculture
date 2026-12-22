
import os
from PIL import Image

dataset_path = "dataset/soil_images"

soil_types = [
    "Black_Soil",
    "Red_Soil",
    "Alluvial_Soil",
    "Clay_Soil",
    "Sandy_Soil"
]

print("SOIL IMAGE TESTING")
print("-------------------------")

for soil in soil_types:

    folder = os.path.join(dataset_path, soil)

    print("\nTesting:", soil)

    if not os.path.exists(folder):
        print("Folder not found!")
        continue

    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    for image_name in images:

        image_path = os.path.join(folder, image_name)

        try:
            img = Image.open(image_path)
            img.verify()

            print(image_name, "- Valid image")

        except Exception as e:
            print(image_name, "- Invalid image:", e)

print("\nImage testing completed!")
