
import os
import matplotlib.pyplot as plt
from PIL import Image

dataset_path = "dataset/soil_images"

soil_types = [
    "Black_Soil",
    "Red_Soil",
    "Alluvial_Soil",
    "Clay_Soil",
    "Sandy_Soil"
]

plt.figure(figsize=(15, 8))

for i, soil in enumerate(soil_types):

    folder = os.path.join(dataset_path, soil)

    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if images:
        image_path = os.path.join(folder, images[0])

        img = Image.open(image_path)

        plt.subplot(1, 5, i + 1)
        plt.imshow(img)
        plt.title(soil)
        plt.axis("off")

plt.tight_layout()
plt.show()
