
import os
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np
import pandas as pd
import joblib
from PIL import Image, ImageTk


# -----------------------------------------
# PATHS AND CONFIGURATION
# -----------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

crop_model_path = os.path.join(
    BASE_DIR,
    "models",
    "crop_recommendation_model.pkl"
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")


# -----------------------------------------
# LOAD CROP RECOMMENDATION MODEL
# -----------------------------------------

crop_model = None

try:
    if os.path.exists(crop_model_path):
        crop_model = joblib.load(crop_model_path)
        print("Crop recommendation model loaded successfully.")
    else:
        print("Crop model file not found:", crop_model_path)

except Exception as error:
    print("Crop model loading error:", error)


# -----------------------------------------
# SOIL PARAMETER DEFAULTS
# -----------------------------------------

soil_parameters = {
    "Alluvial": {
        "N": 80,
        "P": 45,
        "K": 40,
        "temperature": 25,
        "humidity": 75,
        "ph": 6.5,
        "rainfall": 100
    },

    "Black": {
        "N": 60,
        "P": 40,
        "K": 50,
        "temperature": 28,
        "humidity": 65,
        "ph": 7.2,
        "rainfall": 90
    },

    "Clay": {
        "N": 50,
        "P": 35,
        "K": 45,
        "temperature": 24,
        "humidity": 80,
        "ph": 6.8,
        "rainfall": 120
    },

    "Red": {
        "N": 40,
        "P": 30,
        "K": 35,
        "temperature": 27,
        "humidity": 60,
        "ph": 6.0,
        "rainfall": 85
    },

    "Sandy": {
        "N": 30,
        "P": 25,
        "K": 30,
        "temperature": 30,
        "humidity": 50,
        "ph": 6.3,
        "rainfall": 60
    }
}


# -----------------------------------------
# SOIL IMAGE CLASSIFICATION
# -----------------------------------------

def classify_soil_from_image(image):

    image = image.convert("RGB")
    resized_image = image.resize((128, 128))

    image_array = np.array(resized_image).astype("float32")

    mean_rgb = np.mean(image_array, axis=(0, 1))

    red = mean_rgb[0]
    green = mean_rgb[1]
    blue = mean_rgb[2]

    brightness = np.mean(mean_rgb)
    saturation = max(mean_rgb) - min(mean_rgb)

    if brightness < 85:
        return "Black"

    elif red > green * 1.15 and red > blue * 1.10:
        return "Red"

    elif brightness > 155 and saturation < 55:
        return "Sandy"

    elif saturation > 45 and brightness < 155:
        return "Clay"

    else:
        return "Alluvial"


# -----------------------------------------
# MAIN APPLICATION
# -----------------------------------------

class SmartAgricultureApp(ctk.CTk):

    def __init__(self):

        super().__init__()

        self.title("AI Smart Agriculture Dashboard")
        self.geometry("1200x780")
        self.minsize(1000, 700)

        self.selected_image = None
        self.image_reference = None

        self.create_header()
        self.create_dashboard()

    # -------------------------------------
    # HEADER
    # -------------------------------------

    def create_header(self):

        header = ctk.CTkFrame(
            self,
            corner_radius=15,
            fg_color="#14532D"
        )

        header.pack(
            fill="x",
            padx=20,
            pady=(20, 10)
        )

        title = ctk.CTkLabel(
            header,
            text="AI SMART AGRICULTURE",
            font=("Arial", 28, "bold"),
            text_color="white"
        )

        title.pack(pady=(15, 5))

        subtitle = ctk.CTkLabel(
            header,
            text="Soil Analysis and Crop Recommendation System",
            font=("Arial", 14),
            text_color="#DCFCE7"
        )

        subtitle.pack(pady=(0, 15))

    # -------------------------------------
    # DASHBOARD LAYOUT
    # -------------------------------------

    def create_dashboard(self):

        main_frame = ctk.CTkFrame(
            self,
            corner_radius=15
        )

        main_frame.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=10
        )

        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)
        main_frame.grid_rowconfigure(0, weight=1)

        self.create_image_section(main_frame)
        self.create_input_section(main_frame)

    # -------------------------------------
    # IMAGE UPLOAD SECTION
    # -------------------------------------

    def create_image_section(self, parent):

        image_frame = ctk.CTkFrame(
            parent,
            corner_radius=15
        )

        image_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=10,
            pady=10
        )

        title = ctk.CTkLabel(
            image_frame,
            text="Soil Image Analysis",
            font=("Arial", 21, "bold")
        )

        title.pack(pady=15)

        self.image_label = ctk.CTkLabel(
            image_frame,
            text="Upload a soil image\n\nNo image selected",
            width=350,
            height=250,
            fg_color="#263238",
            corner_radius=10,
            font=("Arial", 16)
        )

        self.image_label.pack(
            padx=20,
            pady=15,
            fill="both",
            expand=True
        )

        upload_button = ctk.CTkButton(
            image_frame,
            text="Upload Soil Image",
            command=self.upload_image,
            height=40,
            font=("Arial", 15, "bold")
        )

        upload_button.pack(
            padx=20,
            pady=10,
            fill="x"
        )

        self.soil_result = ctk.CTkLabel(
            image_frame,
            text="Estimated Soil: Not detected",
            font=("Arial", 17, "bold"),
            text_color="#86EFAC"
        )

        self.soil_result.pack(pady=15)

        self.crop_result = ctk.CTkLabel(
            image_frame,
            text="Recommended Crop: Not available",
            font=("Arial", 17, "bold"),
            text_color="#FDE68A",
            wraplength=350
        )

        self.crop_result.pack(pady=10)

    # -------------------------------------
    # INPUT SECTION
    # -------------------------------------

    def create_input_section(self, parent):

        input_frame = ctk.CTkFrame(
            parent,
            corner_radius=15
        )

        input_frame.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=10,
            pady=10
        )

        title = ctk.CTkLabel(
            input_frame,
            text="Crop Recommendation Inputs",
            font=("Arial", 21, "bold")
        )

        title.pack(pady=15)

        form_frame = ctk.CTkScrollableFrame(
            input_frame,
            fg_color="transparent"
        )

        form_frame.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=5
        )

        self.entries = {}

        fields = [
            ("N", "Nitrogen (N)", "80"),
            ("P", "Phosphorus (P)", "45"),
            ("K", "Potassium (K)", "40"),
            ("temperature", "Temperature (°C)", "25"),
            ("humidity", "Humidity (%)", "75"),
            ("ph", "Soil pH", "6.5"),
            ("rainfall", "Rainfall (mm)", "100")
        ]

        for key, label_text, default_value in fields:

            label = ctk.CTkLabel(
                form_frame,
                text=label_text,
                font=("Arial", 14)
            )

            label.pack(
                anchor="w",
                padx=10,
                pady=(8, 2)
            )

            entry = ctk.CTkEntry(
                form_frame,
                height=35,
                font=("Arial", 14)
            )

            entry.pack(
                fill="x",
                padx=10,
                pady=3
            )

            entry.insert(0, default_value)

            self.entries[key] = entry

        season_label = ctk.CTkLabel(
            form_frame,
            text="Season",
            font=("Arial", 14)
        )

        season_label.pack(
            anchor="w",
            padx=10,
            pady=(10, 2)
        )

        self.season_var = ctk.StringVar(
            value="Kharif"
        )

        self.season_menu = ctk.CTkOptionMenu(
            form_frame,
            values=[
                "Kharif",
                "Rabi",
                "Zaid",
                "Summer",
                "Winter"
            ],
            variable=self.season_var,
            height=35
        )

        self.season_menu.pack(
            fill="x",
            padx=10,
            pady=5
        )

        soil_label = ctk.CTkLabel(
            form_frame,
            text="Soil Type",
            font=("Arial", 14)
        )

        soil_label.pack(
            anchor="w",
            padx=10,
            pady=(10, 2)
        )

        self.soil_var = ctk.StringVar(
            value="Alluvial"
        )

        self.soil_menu = ctk.CTkOptionMenu(
            form_frame,
            values=[
                "Alluvial",
                "Black",
                "Clay",
                "Red",
                "Sandy"
            ],
            variable=self.soil_var,
            command=self.on_soil_change,
            height=35
        )

        self.soil_menu.pack(
            fill="x",
            padx=10,
            pady=5
        )

        recommend_button = ctk.CTkButton(
            form_frame,
            text="Recommend Crop",
            command=self.recommend_crop,
            height=45,
            font=("Arial", 16, "bold"),
            fg_color="#15803D",
            hover_color="#166534"
        )

        recommend_button.pack(
            fill="x",
            padx=10,
            pady=(20, 10)
        )

        reset_button = ctk.CTkButton(
            form_frame,
            text="Reset Inputs",
            command=self.reset_inputs,
            height=40,
            fg_color="#475569",
            hover_color="#334155"
        )

        reset_button.pack(
            fill="x",
            padx=10,
            pady=5
        )

        self.status_label = ctk.CTkLabel(
            input_frame,
            text="Ready",
            font=("Arial", 12),
            text_color="#86EFAC"
        )

        self.status_label.pack(pady=10)

    # -------------------------------------
    # SOIL PARAMETER AUTO FILL
    # -------------------------------------

    def auto_fill_parameters(self, soil_type):

        parameters = soil_parameters.get(soil_type)

        if not parameters:
            return

        for key, value in parameters.items():

            self.entries[key].delete(0, "end")
            self.entries[key].insert(0, str(value))

        self.soil_var.set(soil_type)

    def on_soil_change(self, selected_soil):

        self.auto_fill_parameters(selected_soil)

    # -------------------------------------
    # UPLOAD IMAGE
    # -------------------------------------

    def upload_image(self):

        file_path = filedialog.askopenfilename(
            title="Select Soil Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
                ("All Files", "*.*")
            ]
        )

        if not file_path:
            return

        try:

            image = Image.open(file_path).convert("RGB")

            self.selected_image = image

            preview = image.copy()
            preview.thumbnail((350, 250))

            self.image_reference = ImageTk.PhotoImage(
                preview
            )

            self.image_label.configure(
                image=self.image_reference,
                text=""
            )

            predicted_soil = classify_soil_from_image(image)

            self.soil_var.set(predicted_soil)

            self.auto_fill_parameters(predicted_soil)

            self.soil_result.configure(
                text=f"Estimated Soil: {predicted_soil}"
            )

            self.crop_result.configure(
                text="Recommended Crop: Not available"
            )

            self.status_label.configure(
                text="Soil image analyzed successfully."
            )

        except Exception as error:

            messagebox.showerror(
                "Image Error",
                f"Unable to process image:\n{error}"
            )

    # -------------------------------------
    # CROP RECOMMENDATION
    # -------------------------------------

    def recommend_crop(self):

        if crop_model is None:

            messagebox.showerror(
                "Model Not Found",
                "Crop recommendation model could not be loaded.\n\n"
                "Check that this file exists:\n"
                "models/crop_recommendation_model.pkl"
            )

            return

        try:

            input_values = {}

            for key, entry in self.entries.items():

                value = entry.get().strip()

                if not value:
                    raise ValueError(
                        f"Please enter a value for {key}."
                    )

                input_values[key] = float(value)

            input_values["soil_type"] = self.soil_var.get()
            input_values["season"] = self.season_var.get()

            # Keep the feature names and order consistent
            # with the model's training data.
            feature_columns = [
                "soil_type",
                "N",
                "P",
                "K",
                "temperature",
                "humidity",
                "ph",
                "rainfall",
                "season"
            ]

            input_df = pd.DataFrame(
                [[input_values[column] for column in feature_columns]],
                columns=feature_columns
            )

            prediction = crop_model.predict(input_df)

            predicted_crop = str(prediction[0])

            self.crop_result.configure(
                text=f"Recommended Crop: {predicted_crop}"
            )

            self.status_label.configure(
                text="Crop recommendation generated successfully."
            )

            messagebox.showinfo(
                "Crop Recommendation",
                f"Recommended Crop: {predicted_crop}"
            )

        except ValueError as error:

            messagebox.showerror(
                "Invalid Input",
                str(error)
            )

        except Exception as error:

            messagebox.showerror(
                "Prediction Error",
                "Could not generate crop recommendation.\n\n"
                f"Details: {error}\n\n"
                "Check that the crop model was trained using "
                "the same input columns and feature format."
            )

    # -------------------------------------
    # RESET INPUTS
    # -------------------------------------

    def reset_inputs(self):

        defaults = {
            "N": "80",
            "P": "45",
            "K": "40",
            "temperature": "25",
            "humidity": "75",
            "ph": "6.5",
            "rainfall": "100"
        }

        for key, value in defaults.items():

            self.entries[key].delete(0, "end")
            self.entries[key].insert(0, value)

        self.soil_var.set("Alluvial")
        self.season_var.set("Kharif")

        self.soil_result.configure(
            text="Estimated Soil: Not detected"
        )

        self.crop_result.configure(
            text="Recommended Crop: Not available"
        )

        self.status_label.configure(
            text="Inputs reset."
        )


# -----------------------------------------
# RUN APPLICATION
# -----------------------------------------

if __name__ == "__main__":

    app = SmartAgricultureApp()
    app.mainloop()
