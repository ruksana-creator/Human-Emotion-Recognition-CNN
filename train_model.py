import json
import os
import sys
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Dropout,
    Flatten,
    Dense,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
)
from tensorflow.keras.optimizers import Adam

# 1. Configuration and Paths
TRAIN_DIR = os.path.join("data", "train")
TEST_DIR = os.path.join("data", "test")
MODEL_DIR = "model"
PLOT_DIR = os.path.join("static", "images")
DATA_OUT_DIR = os.path.join("static", "data")

MODEL_PATH = os.path.join(MODEL_DIR, "emotion_cnn_model.h5")
PLOT_PATH = os.path.join(PLOT_DIR, "training_curves.png")
HISTORY_PATH = os.path.join(DATA_OUT_DIR, "training_history.json")

EXPECTED_CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

IMG_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS = 50
NUM_CLASSES = 7


def validate_dataset_directories():
    """Verify FER-2013 train and test folders exist before starting training."""
    for split_dir in (TRAIN_DIR, TEST_DIR):
        if not os.path.isdir(split_dir):
            print(f"[ERROR] Missing dataset folder: {split_dir}")
            print("Download FER-2013 and extract train/ and test/ inside data/.")
            sys.exit(1)

        missing_classes = [
            cls for cls in EXPECTED_CLASSES
            if not os.path.isdir(os.path.join(split_dir, cls))
        ]
        if missing_classes:
            print(f"[ERROR] Missing class folders in {split_dir}: {missing_classes}")
            sys.exit(1)


def build_emotion_cnn(input_shape=(48, 48, 1), num_classes=7):
    """Build a 4-block Convolutional Neural Network for 48x48 grayscale faces."""
    return Sequential([
        # Block 1
        Conv2D(64, (3, 3), padding="same", activation="relu", input_shape=input_shape),
        BatchNormalization(),
        Conv2D(64, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 2
        Conv2D(128, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        Conv2D(128, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 3
        Conv2D(256, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        Conv2D(256, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 4
        Conv2D(512, (3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Classification Head
        Flatten(),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation="softmax"),
    ])


def main():
    validate_dataset_directories()

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(DATA_OUT_DIR, exist_ok=True)

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
    )

    validation_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    print("Detected Class Indices:", train_generator.class_indices)

    model = build_emotion_cnn(input_shape=(48, 48, 1), num_classes=NUM_CLASSES)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=callbacks,
    )

    test_loss, test_accuracy = model.evaluate(validation_generator, verbose=1)
    print(f"Evaluated Test Loss: {test_loss:.4f}")
    print(f"Evaluated Test Accuracy: {test_accuracy * 100:.2f}%")

    # Save genuine training metrics for inspection and plotting
    history_payload = {
        "epochs_completed": len(history.history.get("accuracy", [])),
        "test_loss": round(float(test_loss), 4),
        "test_accuracy_percent": round(float(test_accuracy * 100.0), 2),
        "accuracy": [round(float(v * 100.0), 2) for v in history.history.get("accuracy", [])],
        "val_accuracy": [round(float(v * 100.0), 2) for v in history.history.get("val_accuracy", [])],
        "loss": [round(float(v), 4) for v in history.history.get("loss", [])],
        "val_loss": [round(float(v), 4) for v in history.history.get("val_loss", [])],
    }
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)
    print(f"Saved real training history JSON to {HISTORY_PATH}")

    # Plot actual Accuracy & Loss curves
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy", linewidth=2)
    plt.title("CNN Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss", linewidth=2)
    plt.plot(history.history["val_loss"], label="Validation Loss", linewidth=2)
    plt.title("CNN Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"Saved training curves image to {PLOT_PATH}")


if __name__ == "__main__":
    main()
