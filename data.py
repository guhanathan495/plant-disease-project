import tensorflow as tf
from tensorflow.keras import layers, models
import os

# -------------------------------
# 1️⃣ Load dataset
# -------------------------------
dataset_path = "dataset"  # dataset folder path (healthy + diseased)
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

dataset = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    image_size=(128, 128),  # resize images
    batch_size=32
)

# -------------------------------
# 2️⃣ Build CNN model
# -------------------------------
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    layers.Rescaling(1./255),

    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),

    layers.Dense(1, activation='sigmoid')   # 🔹 IMPORTANT CHANGE
])

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)


model.summary()

# -------------------------------
# 3️⃣ Train the model
# -------------------------------
epochs = 5
model.fit(dataset, epochs=epochs)

# -------------------------------
# 4️⃣ Save the model
# -------------------------------
# Save in current folder

import os

# create folder if not exists
os.makedirs("saved_models", exist_ok=True)

# save model inside saved_models folder
model_save_path = r"C:\Users\Lenovo\plant-disease-project\saved models\plant_model.h5"

model.save(model_save_path)
print(f"✅ Model saved as {model_save_path}")


