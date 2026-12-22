
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import pandas as pd
import joblib
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

soil_model_path = os.path.join(
    BASE_DIR, "models", "soil_classification_model.keras"
)

crop_model_path = os.path.join(
    BASE_DIR, "models", "crop_recommendation_model.pkl"
)
try:
    soil_model = tf.keras.models.load_model(soil_model_path)
    crop_model = joblib.load(crop_model_path)
except Exception as error:
    print("Error loading AI models:", error)
    raise
soil_classes = [
    "Alluvial_Soil",
    "Black_Soil",
    "Clay_Soil",
    "Red_Soil",
    "Sandy_Soil"
]
selected_image = None
image_reference = None
def upload_image():

    global selected_image, image_reference

    file_path = filedialog.askopenfilename(
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png")
        ]
    )

    if not file_path:
        return

    try:
        image = Image.open(file_path).convert("RGB")

        display_image = image.resize((200, 200))

        image_reference = ImageTk.PhotoImage(display_image)

        image_label.config(
            image=image_reference,
            text=""
        )

        image = image.resize((128, 128))

        selected_image = np.array(image) / 255.0

        image_array = np.expand_dims(
            selected_image,
            axis=0
        )

        prediction = soil_model.predict(
            image_array,
            verbose=0
        )

        soil_index = np.argmax(prediction[0])

        soil_name = soil_classes[soil_index]

        soil_result.config(
            text="Predicted Soil: " + soil_name
        )
        soil_type.set(soil_name.replace("_Soil", ""))

    except Exception as error:

        messagebox.showerror(
            "Image Error",
            str(error)
        )


def recommend_crop():

    if selected_image is None:

        messagebox.showwarning(
            "Warning",
            "Please upload a soil image first!"
        )

        return

    try:

        data = pd.DataFrame([{

            "soil_type": soil_type.get(),

            "N": float(n_value.get()),

            "P": float(p_value.get()),

            "K": float(k_value.get()),

            "temperature": float(temp_value.get()),

            "humidity": float(humidity_value.get()),

            "ph": float(ph_value.get()),

            "rainfall": float(rainfall_value.get()),

            "season": season_value.get()

        }])

        prediction = crop_model.predict(data)

        crop = prediction[0]

        crop_result.config(
            text="Recommended Crop: " + crop
        )

    except ValueError:

        messagebox.showerror(
            "Input Error",
            "Please enter valid numerical values and text."
        )

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            str(error)
        )
root = tk.Tk()

root.title("AI Smart Agriculture")

root.geometry("650x600")

root.minsize(400, 400)
main_frame = tk.Frame(root)

main_frame.pack(
    fill="both",
    expand=True
)

canvas = tk.Canvas(main_frame)

scrollbar = tk.Scrollbar(
    main_frame,
    orient="vertical",
    command=canvas.yview
)

scrollable_frame = tk.Frame(canvas)

scrollable_frame.bind(
    "<Configure>",
    lambda event: canvas.configure(
        scrollregion=canvas.bbox("all")
    )
)

canvas_window = canvas.create_window(
    (0, 0),
    window=scrollable_frame,
    anchor="nw"
)

canvas.configure(
    yscrollcommand=scrollbar.set
)

def resize_frame(event):

    canvas.itemconfigure(
        canvas_window,
        width=event.width
    )

canvas.bind(
    "<Configure>",
    resize_frame
)

canvas.pack(
    side="left",
    fill="both",
    expand=True
)

scrollbar.pack(
    side="right",
    fill="y"
)
tk.Label(
    scrollable_frame,
    text="AI SMART AGRICULTURE",
    font=("Arial", 20, "bold"),
    fg="green"
).pack(pady=20)

tk.Label(
    scrollable_frame,
    text="Soil Classification and Crop Recommendation",
    font=("Arial", 11)
).pack(pady=5)
tk.Button(
    scrollable_frame,
    text="Upload Soil Image",
    command=upload_image,
    font=("Arial", 12, "bold"),
    bg="lightblue"
).pack(pady=15)

image_label = tk.Label(
    scrollable_frame,
    text="No image selected",
    width=25,
    height=8
)

image_label.pack(pady=10)

soil_result = tk.Label(
    scrollable_frame,
    text="Predicted Soil: Not available",
    font=("Arial", 12, "bold")
)

soil_result.pack(pady=10)
tk.Label(
    scrollable_frame,
    text="AGRICULTURAL DETAILS",
    font=("Arial", 15, "bold"),
    fg="blue"
).pack(pady=15)
def create_input(label_text):

    tk.Label(
        scrollable_frame,
        text=label_text,
        font=("Arial", 11)
    ).pack(pady=3)

    variable = tk.StringVar()

    tk.Entry(
        scrollable_frame,
        textvariable=variable,
        font=("Arial", 11),
        width=30
    ).pack(pady=5)

    return variable

soil_type = create_input("Soil Type")

n_value = create_input("Nitrogen (N)")

p_value = create_input("Phosphorus (P)")

k_value = create_input("Potassium (K)")

temp_value = create_input("Temperature (°C)")

humidity_value = create_input("Humidity (%)")

ph_value = create_input("Soil pH")

rainfall_value = create_input("Rainfall (mm)")

season_value = create_input("Season")
tk.Button(
    scrollable_frame,
    text="RECOMMEND CROP",
    command=recommend_crop,
    font=("Arial", 13, "bold"),
    bg="green",
    fg="white",
    width=25
).pack(pady=25)
crop_result = tk.Label(
    scrollable_frame,
    text="Recommended Crop: Not available",
    font=("Arial", 14, "bold"),
    fg="green"
)

crop_result.pack(pady=20)
tk.Label(
    scrollable_frame,
    text="AI Smart Agriculture Project",
    font=("Arial", 10),
    fg="gray"
).pack(pady=20)
root.mainloop()
