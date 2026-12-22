
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

print("SOIL CLASSIFICATION MODEL")

DATASET_PATH = "dataset/soil_images"

IMG_SIZE = (128, 128)
BATCH_SIZE = 5
EPOCHS = 10

# Check dataset
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError("Dataset folder not found!")

# Load images without validation split
datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

# Check number of images
print("Total images:", train_data.samples)
print("Soil classes:", train_data.class_indices)

if train_data.samples == 0:
    raise ValueError("No images found!")

# CNN model
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(train_data.num_classes, activation="softmax")
])

# Compile
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train
history = model.fit(
    train_data,
    epochs=EPOCHS
)

# Save model
os.makedirs("models", exist_ok=True)

model.save("models/soil_classification_model.keras")

print("Soil model saved successfully!")
