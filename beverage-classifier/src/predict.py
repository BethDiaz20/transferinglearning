"""
Prediction script for the beverage classifier.

You can run it in two ways:

1) Interactive mode (asks for image path):
    python predict.py

2) Passing the image path directly:
    python predict.py "C:/path/to/image.jpg"
"""

import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from pathlib import Path


# ============================================================
# Load model path
# ============================================================

MODEL_PATH = Path(
    r"C:\Users\User\Documents\ing\TransferLearning\beverage-classifier\data\beverage_model.h5"
)

CLASS_NAMES = ["cola_soda", "natural_water", "orange_juice"]


def load_and_prepare_image(img_path):
    """Load image from path, resize it, normalize it."""
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = preprocess_input(img_array)  # MobileNetV2 normalization
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_image(model, img_path):
    """Predict the beverage category of an image."""
    img_array = load_and_prepare_image(img_path)
    predictions = model.predict(img_array)
    class_index = np.argmax(predictions)
    confidence = float(np.max(predictions))

    return CLASS_NAMES[class_index], confidence


def main():

    # ============================================================
    # Allow interactive input if no argument is provided
    # ============================================================
    if len(sys.argv) < 2:
        img_path = input("Ingresa la ruta de la imagen a analizar: ").strip()
    else:
        img_path = sys.argv[1]

    img_path = Path(img_path)

    if not img_path.exists():
        print(f"\n❌ Error: La ruta '{img_path}' no existe.\n")
        sys.exit(1)

    print("\n📦 Cargando modelo...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✔ Modelo cargado correctamente.\n")

    predicted_class, confidence = predict_image(model, str(img_path))

    print("======================================")
    print(f"🖼  IMAGEN: {img_path}")
    print(f"🤖 PREDICCIÓN: {predicted_class}")
    print(f"📊 CONFIANZA: {confidence:.4f}")
    print("======================================\n")


if __name__ == "__main__":
    main()
