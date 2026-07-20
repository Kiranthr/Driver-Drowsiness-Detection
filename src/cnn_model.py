import os
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
from cnn_model import build_cnn

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
IMAGE_SIZE = (64, 64, 1)

def build_cnn():

    model = models.Sequential([

        layers.Input(shape=IMAGE_SIZE),

        # Normalize pixel values (0-255 → 0-1)
        layers.Rescaling(1./255),

        # Block 1
        layers.Conv2D(32, (3,3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        # Block 2
        layers.Conv2D(64, (3,3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        # Block 3
        layers.Conv2D(128, (3,3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        # Block 4
        layers.Conv2D(256, (3,3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Flatten(),

        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),

        # Output layer (awake / sleepy)
        layers.Dense(1, activation="sigmoid")
    ])

    return model


if __name__ == "__main__":

    model = build_cnn()

    model.summary()