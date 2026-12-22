
import tensorflow as tf
import numpy as np
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

# Load trained model
model = tf.keras.models.load_model(
    "models/soil_classification_model.keras"
)

# Soil class names
class_names = [
    "Alluvial Soil",
    "Black Soil",
    "Clay Soil",
    "Red Soil",
    "Sandy Soil"
]

# Open file selection window
root = tk.Tk()
root.title("AI Smart Agriculture - Soil Detection")
root.geometry("600x550")

def select_image():

    image_path = filedialog.askopenfilename(
        filetypes=[("Images", "*.jpg *.jpeg *.png")]
    )

    if image_path:

        img = Image.open(image_path).convert("RGB")

        # Display image
        img_display = img.copy()
        img_display.thumbnail((350, 300))

        photo = ImageTk.PhotoImage(img_display)

        image_label.config(image=photo)
        image_label.image = photo

        # Prepare image for prediction
        img = img.resize((128, 128))

        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array, verbose=0)

        index = np.argmax(prediction[0])

        soil_name = class_names[index]
        confidence = prediction[0][index] * 100

        result_label.config(
            text="Predicted Soil: " + soil_name +
            "\nConfidence: " + str(round(confidence, 2)) + "%"
        )

# Heading
heading = tk.Label(
    root,
    text="SOIL IMAGE CLASSIFICATION",
    font=("Arial", 18, "bold")
)
heading.pack(pady=15)

# Select button
select_button = tk.Button(
    root,
    text="Select Soil Image",
    font=("Arial", 12),
    command=select_image
)
select_button.pack(pady=10)

# Image display
image_label = tk.Label(root)
image_label.pack(pady=10)

# Prediction result
result_label = tk.Label(
    root,
    text="Upload a soil image to begin",
    font=("Arial", 14, "bold")
)
result_label.pack(pady=15)

root.mainloop()
