
import tensorflow as tf
import os

model_path = "models/soil_classification_model.keras"

if os.path.exists(model_path):

    model = tf.keras.models.load_model(model_path)

    print("Soil model loaded successfully!")

    model.summary()

else:
    print("Model file not found!")
