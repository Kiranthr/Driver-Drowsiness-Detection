import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
from cnn_model import build_cnn

# ----------------------------
# Configuration
# ----------------------------

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 20

TRAIN_PATH = "data/data/MRL/data/train"
VAL_PATH = "data/data/MRL/data/val"

# ----------------------------
# Load Dataset
# ----------------------------

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    image_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=True,
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_PATH,
    image_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# ----------------------------
# Improve Performance
# ----------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ----------------------------
# Build Model
# ----------------------------

model = build_cnn()

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ----------------------------
# Callbacks
# ----------------------------

checkpoint = ModelCheckpoint(
    "models/eye_classifier.keras",
    save_best_only=True,
    monitor="val_accuracy",
    mode="max"
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# ----------------------------
# Train
# ----------------------------

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop]
)

# ----------------------------
# Plot Accuracy
# ----------------------------

plt.figure(figsize=(8,5))
plt.plot(history.history["accuracy"], label="Train")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# ----------------------------
# Plot Loss
# ----------------------------

plt.figure(figsize=(8,5))
plt.plot(history.history["loss"], label="Train")
plt.plot(history.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

print("\nTraining Completed!")
print("Best model saved to models/eye_classifier.keras")