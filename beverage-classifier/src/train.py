"""
Training script for beverage classifier using Transfer Learning (MobileNetV2).
Loads images from Windows absolute paths, trains the model, evaluates metrics,
and saves the final model into the data folder.
"""

import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import precision_score, recall_score, f1_score
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
#   ABSOLUTE DIRECTORIES (YOUR EXACT WINDOWS ROUTES)
# ============================================================

TRAIN_DIR = Path(r"C:\Users\User\Documents\ing\TransferLearning\beverage-classifier\data\train")
VAL_DIR = Path(r"C:\Users\User\Documents\ing\TransferLearning\beverage-classifier\data\val")
MODEL_OUTPUT = Path(r"C:\Users\User\Documents\ing\TransferLearning\beverage-classifier\data\beverage_model.h5")


# ============================================================
#   CONFIGURATION
# ============================================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10


# ============================================================
#   LOAD DATASETS
# ============================================================

def load_datasets():
    print("\nLoading dataset...")
    print("Train path:", TRAIN_DIR)
    print("Val path:", VAL_DIR)

    train_ds = image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_ds = image_dataset_from_directory(
        VAL_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    class_names = train_ds.class_names
    print("\nClasses detected:", class_names)

    return train_ds, val_ds, class_names


# ============================================================
#   BUILD TRANSFER LEARNING MODEL
# ============================================================

def create_model(num_classes):
    print("\nBuilding MobileNetV2 Transfer Learning model...")

    base_model = MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False  # Freeze pretrained layers

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    output_layer = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=output_layer)

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
#   TRAINING HISTORY PLOTS
# ============================================================

def plot_history(history):
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["accuracy"])
    plt.plot(history.history["val_accuracy"])
    plt.title("Accuracy")
    plt.legend(["Train", "Validation"])
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.plot(history.history["loss"])
    plt.plot(history.history["val_loss"])
    plt.title("Loss")
    plt.legend(["Train", "Validation"])
    plt.show()


# ============================================================
#   METRICS: PRECISION, RECALL, F1
# ============================================================

def evaluate_metrics(model, val_ds):
    print("\nEvaluating Precision, Recall, and F1-score...")

    y_true = []
    y_pred = []

    for images, labels in val_ds:
        preds = model.predict(images)
        preds = np.argmax(preds, axis=1)

        y_true.extend(labels.numpy())
        y_pred.extend(preds)

    precision = precision_score(y_true, y_pred, average="macro")
    recall = recall_score(y_true, y_pred, average="macro")
    f1 = f1_score(y_true, y_pred, average="macro")

    print("\n===== METRICS =====")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    return precision, recall, f1


# ============================================================
#   MAIN FUNCTION
# ============================================================

def main():

    train_ds, val_ds, class_names = load_datasets()
    model = create_model(len(class_names))

    print("\nStarting training...\n")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[early_stop]
    )

    print(f"\nSaving model to: {MODEL_OUTPUT}")
    model.save(MODEL_OUTPUT)

    plot_history(history)
    evaluate_metrics(model, val_ds)

    print("\nTraining completed successfully!")


# ============================================================
#   ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
