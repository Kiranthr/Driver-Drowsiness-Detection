import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32

TEST_PATH = "data/data/MRL/data/test"

# Load Test Dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_PATH,
    image_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

AUTOTUNE = tf.data.AUTOTUNE
test_ds = test_ds.cache().prefetch(AUTOTUNE)

# Load Model
model = tf.keras.models.load_model("models/eye_classifier.keras")

# Evaluate
loss, accuracy = model.evaluate(test_ds)

print(f"\nTest Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy:.4f}")

# Predictions
y_true = []
y_pred = []

for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)
    predictions = (predictions > 0.5).astype(int)

    y_true.extend(labels.numpy().flatten())
    y_pred.extend(predictions.flatten())

print("\nClassification Report")
print(classification_report(y_true, y_pred, target_names=["awake", "sleepy"]))

print("\nConfusion Matrix")
print(confusion_matrix(y_true, y_pred))