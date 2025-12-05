import tensorflow as tf
import numpy as np
import sys
from tensorflow.keras.preprocessing import image

def predict_image(model_path, img_path, class_names):
    model = tf.keras.models.load_model(model_path)

    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    predictions = model.predict(img_array)
    class_index = np.argmax(predictions)

    return class_names[class_index]

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python utils.py <model_path> <image_path>")
        sys.exit(1)

    model_path = sys.argv[1]
    img_path = sys.argv[2]

    # Default class labels (update if needed)
    class_names = ["cola_soda", "orange_juice", "natural_water"]

    result = predict_image(model_path, img_path, class_names)
    print("Prediction:", result)