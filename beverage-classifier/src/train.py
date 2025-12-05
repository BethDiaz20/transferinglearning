import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from model import create_model
import matplotlib.pyplot as plt
import os

DATA_DIR = "data/"
BATCH_SIZE = 32
IMG_SIZE = (224, 224)

def load_datasets():
    train_ds = image_dataset_from_directory(
        os.path.join(DATA_DIR, "train"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    val_ds = image_dataset_from_directory(
        os.path.join(DATA_DIR, "val"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    print("Classes found:", class_names)

    return train_ds, val_ds, class_names

def plot_history(history):
    # Accuracy Plot
    plt.figure(figsize=(8, 4))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.legend()
    plt.title('Accuracy')
    plt.show()

    # Loss Plot
    plt.figure(figsize=(8, 4))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.title('Loss')
    plt.show()

def main():

    train_ds, val_ds, class_names = load_datasets()

    model = create_model(len(class_names))

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10
    )

    model.save("beverage_model.h5")
    print("Model saved as beverage_model.h5")

    plot_history(history)

if __name__ == "__main__":
    main()