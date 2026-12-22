
import os
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image
import numpy as np
import tensorflow as tf
import pandas as pd
import joblib


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

soil_model_path = os.path.join(
    BASE_DIR, "models", "soil_classification_model.keras"
)

crop_model_path = os.path.join(
    BASE_DIR, "models", "crop_recommendation_model.pkl"
)

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("green")

BG_COLOR = "#F3F8F3"
SIDEBAR_COLOR = "#123D2A"
CARD_COLOR = "#FFFFFF"
PRIMARY_GREEN = "#198754"
DARK_GREEN = "#14532D"
LIGHT_GREEN = "#E4F3E8"
TEXT_COLOR = "#263B2D"
SECONDARY_TEXT = "#718174"
BORDER_COLOR = "#DCE9DE"

soil_classes = [
    "Alluvial_Soil",
    "Black_Soil",
    "Clay_Soil",
    "Red_Soil",
    "Sandy_Soil"
]

soil_options = [
    "Alluvial",
    "Black",
    "Clay",
    "Red",
    "Sandy"
]

soil_parameters = {
    "Alluvial": {
        "N": 80,
        "P": 45,
        "K": 40,
        "temperature": 25,
        "humidity": 70,
        "ph": 6.5,
        "rainfall": 120,
        "season": "Kharif"
    },
    "Black": {
        "N": 100,
        "P": 60,
        "K": 50,
        "temperature": 30,
        "humidity": 65,
        "ph": 7.5,
        "rainfall": 100,
        "season": "Kharif"
    },
    "Clay": {
        "N": 70,
        "P": 40,
        "K": 45,
        "temperature": 28,
        "humidity": 75,
        "ph": 6.8,
        "rainfall": 110,
        "season": "Kharif"
    },
    "Red": {
        "N": 50,
        "P": 35,
        "K": 30,
        "temperature": 27,
        "humidity": 60,
        "ph": 6.0,
        "rainfall": 90,
        "season": "Rabi"
    },
    "Sandy": {
        "N": 40,
        "P": 25,
        "K": 20,
        "temperature": 32,
        "humidity": 50,
        "ph": 6.5,
        "rainfall": 70,
        "season": "Summer"
    }
}

try:
    if not os.path.exists(soil_model_path):
        raise FileNotFoundError(soil_model_path)

    if not os.path.exists(crop_model_path):
        raise FileNotFoundError(crop_model_path)

    soil_model = tf.keras.models.load_model(soil_model_path)
    crop_model = joblib.load(crop_model_path)

except Exception as error:
    print("AI Model Loading Error:", error)
    raise


selected_image = None
image_reference = None

root = ctk.CTk()
root.title("AI Smart Agriculture Dashboard")
root.geometry("1250x850")
root.minsize(950, 650)
root.configure(fg_color=BG_COLOR)

root.grid_columnconfigure(1, weight=1)
root.grid_rowconfigure(0, weight=1)


sidebar = ctk.CTkFrame(
    root,
    width=230,
    corner_radius=0,
    fg_color=SIDEBAR_COLOR
)

sidebar.grid(row=0, column=0, sticky="nsew")
sidebar.grid_propagate(False)

ctk.CTkLabel(
    sidebar,
    text="🌱",
    font=("Arial", 40)
).pack(anchor="w", padx=22, pady=(30, 5))

ctk.CTkLabel(
    sidebar,
    text="SMART AGRI",
    font=("Arial", 22, "bold"),
    text_color="white"
).pack(anchor="w", padx=22)

ctk.CTkLabel(
    sidebar,
    text="AI FARMING SYSTEM",
    font=("Arial", 10, "bold"),
    text_color="#A8D5B5"
).pack(anchor="w", padx=22, pady=(3, 35))

ctk.CTkLabel(
    sidebar,
    text="MAIN MENU",
    font=("Arial", 10, "bold"),
    text_color="#91BBA0"
).pack(anchor="w", padx=22, pady=8)


def create_sidebar_button(text):
    button = ctk.CTkButton(
        sidebar,
        text=text,
        anchor="w",
        height=43,
        corner_radius=9,
        fg_color="transparent",
        hover_color="#24563A",
        text_color="white",
        font=("Arial", 13, "bold")
    )
    button.pack(fill="x", padx=12, pady=5)
    return button


dashboard_btn = create_sidebar_button("  🏠   Dashboard")
soil_btn = create_sidebar_button("  🌿   Soil Classification")
crop_btn = create_sidebar_button("  🌾   Crop Recommendation")

ctk.CTkLabel(sidebar, text="").pack(expand=True)

ctk.CTkFrame(
    sidebar,
    height=1,
    fg_color="#41664D"
).pack(fill="x", padx=18, pady=10)

ctk.CTkLabel(
    sidebar,
    text="AI Smart Agriculture",
    font=("Arial", 12, "bold"),
    text_color="white"
).pack(pady=5)

ctk.CTkLabel(
    sidebar,
    text="Intelligent Farming Solutions",
    font=("Arial", 10),
    text_color="#A8D5B5"
).pack(pady=(0, 20))


main_area = ctk.CTkFrame(
    root,
    fg_color=BG_COLOR,
    corner_radius=0
)

main_area.grid(row=0, column=1, sticky="nsew")
main_area.grid_columnconfigure(0, weight=1)
main_area.grid_rowconfigure(1, weight=1)


header = ctk.CTkFrame(
    main_area,
    fg_color=CARD_COLOR,
    corner_radius=0,
    height=85
)

header.grid(row=0, column=0, sticky="ew")
header.grid_columnconfigure(0, weight=1)

ctk.CTkLabel(
    header,
    text="Agriculture Dashboard",
    font=("Arial", 23, "bold"),
    text_color=DARK_GREEN
).grid(row=0, column=0, sticky="w", padx=30, pady=(15, 0))

ctk.CTkLabel(
    header,
    text="AI-powered soil analysis and crop recommendation",
    font=("Arial", 11),
    text_color=SECONDARY_TEXT
).grid(row=1, column=0, sticky="w", padx=30, pady=(0, 12))

ctk.CTkLabel(
    header,
    text="🌱 SMART FARMING",
    font=("Arial", 11, "bold"),
    text_color=PRIMARY_GREEN
).grid(row=0, column=1, rowspan=2, padx=25)


dashboard = ctk.CTkScrollableFrame(
    main_area,
    fg_color=BG_COLOR,
    corner_radius=0
)

dashboard.grid(
    row=1,
    column=0,
    sticky="nsew",
    padx=20,
    pady=15
)

dashboard.grid_columnconfigure(
    (0, 1),
    weight=1,
    uniform="dashboard"
)


welcome_frame = ctk.CTkFrame(
    dashboard,
    fg_color=LIGHT_GREEN,
    corner_radius=15
)

welcome_frame.grid(
    row=0,
    column=0,
    columnspan=2,
    sticky="ew",
    padx=5,
    pady=(0, 18)
)

ctk.CTkLabel(
    welcome_frame,
    text="Welcome to Smart Agriculture 🌱",
    font=("Arial", 20, "bold"),
    text_color=DARK_GREEN
).pack(anchor="w", padx=22, pady=(18, 5))

ctk.CTkLabel(
    welcome_frame,
    text="Analyze soil and discover suitable crops using Artificial Intelligence.",
    font=("Arial", 12),
    text_color=TEXT_COLOR
).pack(anchor="w", padx=22, pady=(0, 18))


def create_stat_card(parent, title, value, subtitle, column):
    card = ctk.CTkFrame(
        parent,
        fg_color=CARD_COLOR,
        corner_radius=13,
        border_width=1,
        border_color=BORDER_COLOR
    )

    card.grid(
        row=1,
        column=column,
        sticky="ew",
        padx=5,
        pady=(0, 18)
    )

    ctk.CTkLabel(
        card,
        text=title,
        font=("Arial", 12, "bold"),
        text_color=SECONDARY_TEXT
    ).pack(anchor="w", padx=18, pady=(15, 5))

    value_label = ctk.CTkLabel(
        card,
        text=value,
        font=("Arial", 19, "bold"),
        text_color=PRIMARY_GREEN
    )

    value_label.pack(anchor="w", padx=18, pady=2)

    ctk.CTkLabel(
        card,
        text=subtitle,
        font=("Arial", 10),
        text_color=SECONDARY_TEXT
    ).pack(anchor="w", padx=18, pady=(2, 15))

    return value_label


soil_stat = create_stat_card(
    dashboard,
    "SOIL STATUS",
    "Not analyzed",
    "Upload a soil image",
    0
)

crop_stat = create_stat_card(
    dashboard,
    "CROP STATUS",
    "Not available",
    "Awaiting recommendation",
    1
)


soil_card = ctk.CTkFrame(
    dashboard,
    fg_color=CARD_COLOR,
    corner_radius=15,
    border_width=1,
    border_color=BORDER_COLOR
)

soil_card.grid(
    row=2,
    column=0,
    sticky="nsew",
    padx=5,
    pady=5
)

ctk.CTkLabel(
    soil_card,
    text="🌿 SOIL CLASSIFICATION",
    font=("Arial", 16, "bold"),
    text_color=DARK_GREEN
).pack(anchor="w", padx=18, pady=(18, 10))

ctk.CTkLabel(
    soil_card,
    text="Upload an image to identify the soil type.",
    font=("Arial", 11),
    text_color=SECONDARY_TEXT
).pack(anchor="w", padx=18, pady=(0, 12))

image_label = ctk.CTkLabel(
    soil_card,
    text="📷\n\nUpload Soil Image",
    width=230,
    height=180,
    corner_radius=12,
    fg_color="#EDF5EF",
    text_color=SECONDARY_TEXT,
    font=("Arial", 14, "bold")
)

image_label.pack(padx=18, pady=8)

soil_result = ctk.CTkLabel(
    soil_card,
    text="Predicted Soil: Not available",
    font=("Arial", 12, "bold"),
    text_color=PRIMARY_GREEN
)

soil_result.pack(pady=12)


details_card = ctk.CTkFrame(
    dashboard,
    fg_color=CARD_COLOR,
    corner_radius=15,
    border_width=1,
    border_color=BORDER_COLOR
)

details_card.grid(
    row=2,
    column=1,
    sticky="nsew",
    padx=5,
    pady=5
)

ctk.CTkLabel(
    details_card,
    text="🌾 AGRICULTURAL DETAILS",
    font=("Arial", 16, "bold"),
    text_color=DARK_GREEN
).pack(anchor="w", padx=18, pady=(18, 5))

ctk.CTkLabel(
    details_card,
    text="Select soil type to auto-fill agricultural details.",
    font=("Arial", 11),
    text_color=SECONDARY_TEXT
).pack(anchor="w", padx=18, pady=(0, 12))


soil_type = tk.StringVar(value="Alluvial")

n_value = tk.StringVar()
p_value = tk.StringVar()
k_value = tk.StringVar()
temp_value = tk.StringVar()
humidity_value = tk.StringVar()
ph_value = tk.StringVar()
rainfall_value = tk.StringVar()
season_value = tk.StringVar()


details_grid = ctk.CTkFrame(
    details_card,
    fg_color="transparent"
)

details_grid.pack(fill="x", padx=10, pady=5)

details_grid.grid_columnconfigure(
    (0, 1),
    weight=1
)


status_label = ctk.CTkLabel(
    details_card,
    text="Select a soil type to fill parameters automatically.",
    font=("Arial", 10, "bold"),
    text_color=SECONDARY_TEXT,
    wraplength=350
)


def auto_fill_parameters(selected_soil):
    values = soil_parameters.get(selected_soil)

    if values is None:
        return

    n_value.set(str(values["N"]))
    p_value.set(str(values["P"]))
    k_value.set(str(values["K"]))
    temp_value.set(str(values["temperature"]))
    humidity_value.set(str(values["humidity"]))
    ph_value.set(str(values["ph"]))
    rainfall_value.set(str(values["rainfall"]))
    season_value.set(str(values["season"]))

    status_label.configure(
        text=f"✓ Parameters automatically filled for {selected_soil} Soil",
        text_color=PRIMARY_GREEN
    )


def create_input(parent, label_text, variable, row, column):
    frame = ctk.CTkFrame(
        parent,
        fg_color="transparent"
    )

    frame.grid(
        row=row,
        column=column,
        sticky="ew",
        padx=8,
        pady=5
    )

    ctk.CTkLabel(
        frame,
        text=label_text,
        font=("Arial", 11, "bold"),
        text_color=TEXT_COLOR
    ).pack(anchor="w", pady=(0, 5))

    entry = ctk.CTkEntry(
        frame,
        textvariable=variable,
        height=36,
        corner_radius=8,
        border_color=BORDER_COLOR,
        fg_color="#F8FBF8",
        text_color=TEXT_COLOR,
        font=("Arial", 12),
        placeholder_text="Enter " + label_text
    )

    entry.pack(fill="x")
    return entry


soil_frame = ctk.CTkFrame(
    details_grid,
    fg_color="transparent"
)

soil_frame.grid(
    row=0,
    column=0,
    sticky="ew",
    padx=8,
    pady=5
)

ctk.CTkLabel(
    soil_frame,
    text="Soil Type",
    font=("Arial", 11, "bold"),
    text_color=TEXT_COLOR
).pack(anchor="w", pady=(0, 5))

soil_dropdown = ctk.CTkOptionMenu(
    soil_frame,
    variable=soil_type,
    values=soil_options,
    height=36,
    corner_radius=8,
    fg_color=PRIMARY_GREEN,
    button_color=DARK_GREEN,
    button_hover_color=PRIMARY_GREEN,
    command=auto_fill_parameters
)

soil_dropdown.pack(fill="x")

create_input(details_grid, "Nitrogen (N)", n_value, 0, 1)
create_input(details_grid, "Phosphorus (P)", p_value, 1, 0)
create_input(details_grid, "Potassium (K)", k_value, 1, 1)
create_input(details_grid, "Temperature (°C)", temp_value, 2, 0)
create_input(details_grid, "Humidity (%)", humidity_value, 2, 1)
create_input(details_grid, "Soil pH", ph_value, 3, 0)
create_input(details_grid, "Rainfall (mm)", rainfall_value, 3, 1)
create_input(details_grid, "Season", season_value, 4, 0)

status_label.pack(padx=12, pady=10)


result_card = ctk.CTkFrame(
    dashboard,
    fg_color="#E7F5EA",
    corner_radius=15,
    border_width=1,
    border_color="#C9E4D0"
)

result_card.grid(
    row=3,
    column=0,
    columnspan=2,
    sticky="ew",
    padx=5,
    pady=18
)

ctk.CTkLabel(
    result_card,
    text="🤖 AI CROP RECOMMENDATION",
    font=("Arial", 18, "bold"),
    text_color=DARK_GREEN
).pack(pady=(18, 8))

crop_result = ctk.CTkLabel(
    result_card,
    text="Recommended Crop: Not available",
    font=("Arial", 20, "bold"),
    text_color=PRIMARY_GREEN,
    wraplength=700
)

crop_result.pack(pady=10)

ctk.CTkLabel(
    result_card,
    text="Your recommended crop will appear here after analysis.",
    font=("Arial", 11),
    text_color=SECONDARY_TEXT
).pack(pady=(0, 18))


def upload_image():
    global selected_image
    global image_reference

    file_path = filedialog.askopenfilename(
        title="Select Soil Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png")
        ]
    )

    if not file_path:
        return

    try:
        image = Image.open(file_path).convert("RGB")

        display_image = image.copy()
        display_image.thumbnail((230, 180))

        image_reference = ctk.CTkImage(
            light_image=display_image,
            dark_image=display_image,
            size=display_image.size
        )

        image_label.configure(
            image=image_reference,
            text=""
        )

        model_image = image.resize((128, 128))

        selected_image = (
            np.array(model_image).astype("float32") / 255.0
        )

        image_array = np.expand_dims(
            selected_image,
            axis=0
        )

        prediction = soil_model.predict(
            image_array,
            verbose=0
        )

        if prediction.shape[-1] != len(soil_classes):
            raise ValueError(
                "Model output classes do not match soil_classes."
            )

        soil_index = int(np.argmax(prediction[0]))
        soil_name = soil_classes[soil_index]

        predicted_soil = soil_name.replace("_Soil", "")

        soil_type.set(predicted_soil)

        auto_fill_parameters(predicted_soil)

        soil_result.configure(
            text="Predicted Soil: " +
            soil_name.replace("_", " ")
        )

        soil_stat.configure(
            text=predicted_soil
        )

        crop_result.configure(
            text="Recommended Crop: Not available"
        )

        crop_stat.configure(
            text="Not available"
        )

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
        crop = str(prediction[0])

        crop_result.configure(
            text="🌾 Recommended Crop: " + crop
        )

        crop_stat.configure(text=crop)

        status_label.configure(
            text="✓ Crop recommendation completed successfully.",
            text_color=PRIMARY_GREEN
        )

    except ValueError:
        messagebox.showerror(
            "Input Error",
            "Please enter valid numerical values."
        )

    except Exception as error:
        messagebox.showerror(
            "Prediction Error",
            str(error)
        )


def reset_fields():
    global selected_image
    global image_reference

    selected_image = None
    image_reference = None

    image_label.configure(
        image=None,
        text="📷\n\nUpload Soil Image"
    )

    soil_type.set("Alluvial")

    for variable in [
        n_value,
        p_value,
        k_value,
        temp_value,
        humidity_value,
        ph_value,
        rainfall_value,
        season_value
    ]:
        variable.set("")

    soil_result.configure(
        text="Predicted Soil: Not available"
    )

    crop_result.configure(
        text="Recommended Crop: Not available"
    )

    soil_stat.configure(text="Not analyzed")
    crop_stat.configure(text="Not available")

    status_label.configure(
        text="Select a soil type to fill parameters automatically.",
        text_color=SECONDARY_TEXT
    )


button_frame = ctk.CTkFrame(
    dashboard,
    fg_color="transparent"
)

button_frame.grid(
    row=4,
    column=0,
    columnspan=2,
    pady=(0, 15)
)

ctk.CTkButton(
    button_frame,
    text="📷 Upload Soil Image",
    command=upload_image,
    width=190,
    height=45,
    corner_radius=10,
    fg_color=PRIMARY_GREEN,
    hover_color=DARK_GREEN,
    font=("Arial", 13, "bold")
).grid(row=0, column=0, padx=8, pady=8)

ctk.CTkButton(
    button_frame,
    text="🌾 RECOMMEND CROP",
    command=recommend_crop,
    width=220,
    height=45,
    corner_radius=10,
    fg_color=DARK_GREEN,
    hover_color=PRIMARY_GREEN,
    font=("Arial", 13, "bold")
).grid(row=0, column=1, padx=8, pady=8)

ctk.CTkButton(
    button_frame,
    text="↻ RESET",
    command=reset_fields,
    width=120,
    height=45,
    corner_radius=10,
    fg_color="#E8EEE9",
    hover_color="#D5E2D7",
    text_color=DARK_GREEN,
    font=("Arial", 13, "bold")
).grid(row=0, column=2, padx=8, pady=8)


def scroll_to_section(row_number):
    dashboard.update_idletasks()

    widgets = dashboard.grid_slaves(row=row_number)

    if not widgets:
        return

    widget = widgets[0]
    y_position = widget.winfo_y()

    canvas_box = dashboard._parent_canvas.bbox("all")

    if canvas_box is None:
        return

    total_height = max(1, canvas_box[3])

    dashboard._parent_canvas.yview_moveto(
        y_position / total_height
    )


dashboard_btn.configure(
    command=lambda: scroll_to_section(0)
)

soil_btn.configure(
    command=lambda: scroll_to_section(2)
)

crop_btn.configure(
    command=lambda: scroll_to_section(3)
)


ctk.CTkLabel(
    dashboard,
    text="AI Smart Agriculture | Intelligent Farming Solutions",
    font=("Arial", 10),
    text_color=SECONDARY_TEXT
).grid(
    row=5,
    column=0,
    columnspan=2,
    pady=15
)


root.mainloop()
