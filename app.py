import io
import logging
import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MULTI_CROP_MODEL_PATH = os.path.join(BASE_DIR, "models", "Crop recommendation model.pkl")
LEGACY_CROP_MODEL_PATH = os.path.join(BASE_DIR, "models", "crop_recommendation_model.pkl")

FEATURE_COLUMNS = [
    "soil_type",
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
    "season",
]

VALID_SOIL_TYPES = ["Alluvial", "Black", "Clay", "Red", "Sandy"]
VALID_SEASONS = ["Kharif", "Rabi", "Zaid", "Summer", "Winter"]

SOIL_PARAMETERS = {
    "Alluvial": {
        "N": 80,
        "P": 45,
        "K": 40,
        "temperature": 25,
        "humidity": 75,
        "ph": 6.5,
        "rainfall": 100,
    },
    "Black": {
        "N": 60,
        "P": 40,
        "K": 50,
        "temperature": 28,
        "humidity": 65,
        "ph": 7.2,
        "rainfall": 90,
    },
    "Clay": {
        "N": 50,
        "P": 35,
        "K": 45,
        "temperature": 24,
        "humidity": 80,
        "ph": 6.8,
        "rainfall": 120,
    },
    "Red": {
        "N": 40,
        "P": 30,
        "K": 35,
        "temperature": 27,
        "humidity": 60,
        "ph": 6.0,
        "rainfall": 85,
    },
    "Sandy": {
        "N": 30,
        "P": 25,
        "K": 30,
        "temperature": 30,
        "humidity": 50,
        "ph": 6.3,
        "rainfall": 60,
    },
}

# Mirrors the training dataset from train_yield_model.py so the app remains
# functional even if the pickled model was saved with a different scikit-learn version.
EMBEDDED_TRAINING_DATA = {
    "soil_type": [
        "Alluvial", "Black", "Clay", "Red", "Sandy",
        "Alluvial", "Black", "Clay", "Red", "Sandy",
        "Alluvial", "Black", "Clay", "Red", "Sandy",
    ],
    "N": [90, 60, 50, 40, 30, 85, 65, 55, 45, 35, 95, 70, 52, 42, 32],
    "P": [42, 40, 35, 30, 25, 45, 38, 32, 28, 22, 40, 42, 36, 31, 26],
    "K": [43, 50, 45, 35, 30, 40, 48, 42, 33, 28, 45, 52, 47, 36, 32],
    "temperature": [25, 28, 24, 27, 30, 26, 29, 23, 28, 31, 24, 27, 25, 26, 29],
    "humidity": [75, 65, 80, 60, 50, 78, 68, 82, 62, 52, 73, 66, 79, 58, 48],
    "ph": [6.5, 7.2, 6.8, 6.0, 6.3, 6.4, 7.0, 6.7, 6.1, 6.2, 6.6, 7.1, 6.9, 5.9, 6.4],
    "rainfall": [100, 90, 120, 85, 60, 110, 95, 125, 80, 65, 105, 92, 115, 88, 62],
    "season": [
        "Kharif", "Kharif", "Rabi", "Rabi", "Summer",
        "Kharif", "Rabi", "Kharif", "Rabi", "Summer",
        "Kharif", "Winter", "Rabi", "Winter", "Summer",
    ],
    "crop": [
        "Rice", "Cotton", "Wheat", "Groundnut", "Millet",
        "Rice", "Cotton", "Rice", "Groundnut", "Millet",
        "Rice", "Cotton", "Wheat", "Groundnut", "Millet",
    ],
}

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_fallback_model():
    df = pd.DataFrame(EMBEDDED_TRAINING_DATA)
    X = df[FEATURE_COLUMNS]
    y = df["crop"]

    categorical_features = ["soil_type", "season"]
    numeric_features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numeric", StandardScaler(), numeric_features),
        ]
    )

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


def load_crop_model():
    for candidate, source_label in (
        (MULTI_CROP_MODEL_PATH, "models/Crop recommendation model.pkl"),
        (LEGACY_CROP_MODEL_PATH, "models/crop_recommendation_model.pkl"),
    ):
        if not os.path.exists(candidate):
            continue
        try:
            loaded = joblib.load(candidate)
            classes = list(getattr(loaded, "classes_", []))
            # Prefer the multi-crop model over the single-crop legacy pickle.
            if len(classes) > 1 or candidate == LEGACY_CROP_MODEL_PATH:
                logger.info("Loaded crop model from %s with classes=%s", source_label, classes)
                return loaded, source_label
        except Exception as exc:
            logger.warning("Failed to load %s: %s", source_label, exc)

    logger.info("Training fallback in-memory RandomForest crop recommendation model.")
    return build_fallback_model(), "in-memory-fallback"


def classify_soil_from_image(image: Image.Image):
    rgb_image = image.convert("RGB").resize((128, 128))
    image_array = np.array(rgb_image, dtype="float32")
    mean_rgb = np.mean(image_array, axis=(0, 1))

    red, green, blue = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
    brightness = float(np.mean(mean_rgb))
    saturation = float(max(red, green, blue) - min(red, green, blue))

    if brightness < 85:
        soil_type = "Black"
    elif red > green * 1.15 and red > blue * 1.10:
        soil_type = "Red"
    elif brightness > 155 and saturation < 55:
        soil_type = "Sandy"
    elif saturation > 45 and brightness < 155:
        soil_type = "Clay"
    else:
        soil_type = "Alluvial"

    return soil_type, {
        "red": round(red, 1),
        "green": round(green, 1),
        "blue": round(blue, 1),
        "brightness": round(brightness, 1),
        "saturation": round(saturation, 1),
    }


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # Stay under Vercel's 4.5 MB payload limit

crop_model, crop_model_source = load_crop_model()


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.errorhandler(413)
def handle_file_too_large(_error):
    return jsonify({"error": "Image file is too large. Please upload a file under 4 MB."}), 413


@app.route("/")
def index():
    return render_template(
        "index.html",
        soil_types=VALID_SOIL_TYPES,
        seasons=VALID_SEASONS,
        default_params=SOIL_PARAMETERS["Alluvial"],
    )


@app.route("/api/health")
def health():
    classes = [str(c) for c in getattr(crop_model, "classes_", [])]
    return jsonify(
        {
            "status": "ok",
            "model_source": crop_model_source,
            "available_crops": classes,
            "soil_types": VALID_SOIL_TYPES,
            "seasons": VALID_SEASONS,
        }
    )


@app.route("/api/soil-defaults")
def soil_defaults():
    return jsonify(SOIL_PARAMETERS)


@app.route("/api/classify-soil", methods=["POST"])
def classify_soil():
    uploaded_file = request.files.get("image")
    if uploaded_file is None or uploaded_file.filename == "":
        return jsonify({"error": "Please select a soil image file to upload."}), 400

    ext = os.path.splitext(uploaded_file.filename)[1].lower()
    if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
        return jsonify({"error": "Unsupported image format. Use JPG, PNG, BMP, or WEBP."}), 400

    try:
        raw_bytes = uploaded_file.read()
        if not raw_bytes:
            return jsonify({"error": "Uploaded image file is empty."}), 400

        with Image.open(io.BytesIO(raw_bytes)) as img:
            soil_type, metrics = classify_soil_from_image(img)

        return jsonify(
            {
                "soil_type": soil_type,
                "parameters": SOIL_PARAMETERS[soil_type],
                "metrics": metrics,
                "method": "RGB brightness and saturation heuristic (main1.py)",
            }
        )
    except UnidentifiedImageError:
        return jsonify({"error": "Could not read the uploaded file as a valid image."}), 400
    except Exception as exc:
        logger.exception("Error classifying soil image")
        return jsonify({"error": f"Unable to process image: {exc}"}), 500


@app.route("/api/recommend-crop", methods=["POST"])
def recommend_crop():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON request body."}), 400

    soil_type = str(payload.get("soil_type", "")).strip()
    season = str(payload.get("season", "")).strip()

    if soil_type not in VALID_SOIL_TYPES:
        return jsonify({"error": f"Invalid soil type. Choose one of: {', '.join(VALID_SOIL_TYPES)}."}), 400
    if season not in VALID_SEASONS:
        return jsonify({"error": f"Invalid season. Choose one of: {', '.join(VALID_SEASONS)}."}), 400

    numeric_ranges = {
        "N": (0, 500, "Nitrogen (N)"),
        "P": (0, 500, "Phosphorus (P)"),
        "K": (0, 500, "Potassium (K)"),
        "temperature": (-10, 65, "Temperature (°C)"),
        "humidity": (0, 100, "Humidity (%)"),
        "ph": (0, 14, "Soil pH"),
        "rainfall": (0, 2000, "Rainfall (mm)"),
    }

    parsed_values = {"soil_type": soil_type, "season": season}
    for key, (min_val, max_val, label) in numeric_ranges.items():
        raw = payload.get(key)
        if raw is None or str(raw).strip() == "":
            return jsonify({"error": f"Please enter a value for {label}."}), 400
        try:
            num = float(raw)
        except (TypeError, ValueError):
            return jsonify({"error": f"{label} must be a valid number."}), 400
        if not np.isfinite(num) or num < min_val or num > max_val:
            return jsonify({"error": f"{label} must be between {min_val} and {max_val}."}), 400
        parsed_values[key] = num

    try:
        input_df = pd.DataFrame(
            [[parsed_values[col] for col in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS,
        )
        predicted_crop = str(crop_model.predict(input_df)[0])

        probabilities = []
        if hasattr(crop_model, "predict_proba") and hasattr(crop_model, "classes_"):
            probs = crop_model.predict_proba(input_df)[0]
            pairs = sorted(
                zip((str(c) for c in crop_model.classes_), (float(p) for p in probs)),
                key=lambda item: item[1],
                reverse=True,
            )
            probabilities = [
                {"crop": crop, "confidence": round(prob * 100, 1)}
                for crop, prob in pairs
            ]

        return jsonify(
            {
                "recommended_crop": predicted_crop,
                "probabilities": probabilities,
                "model_source": crop_model_source,
                "inputs": parsed_values,
            }
        )
    except Exception as exc:
        logger.exception("Error generating crop recommendation")
        return jsonify({"error": f"Could not generate crop recommendation: {exc}"}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
