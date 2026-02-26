import tensorflow as tf
import numpy as np
import cv2
import os

# ===== Load trained model =====
model_path = r"C:\Users\Lenovo\plant-disease-project\saved_models\plant\plant_model.h5"


if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model not found: {model_path}")

model = tf.keras.models.load_model(model_path)

# ===== Load test image =====
# 'r' சேர்ப்பது விண்டோஸ் பாதைகளில் உள்ள பிழைகளைத் தவிர்க்க உதவும்
img_path = "1.jpg"







if not os.path.exists(img_path):
    raise FileNotFoundError(f"Test image not found: {img_path}")

img = cv2.imread(img_path, cv2.IMREAD_COLOR)
if img is None:
    raise ValueError(f"Failed to read image: {img_path}")

img = cv2.resize(img, (128, 128))   # same size used in training
img = np.expand_dims(img, axis=0) / 255.0

# ===== Predict =====
pred = model.predict(img)[0][0]
print("Raw prediction value:", pred)

if pred > 0.5:
    print("🟥 Diseased Plant")
else:
    print("🟩 Healthy Plant")
