import tensorflow as tf

# -----------------------------
# Configuration
# -----------------------------
IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32

TRAIN_PATH = "data/data/MRL/data/train"
VAL_PATH = "data/data/MRL/data/val"
TEST_PATH = "data/data/MRL/data/test"

# -----------------------------
# Load Train Dataset
# -----------------------------
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    labels="inferred",
    label_mode="binary",
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    shuffle=True,
    seed=42
)

# -----------------------------
# Load Validation Dataset
# -----------------------------
validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_PATH,
    labels="inferred",
    label_mode="binary",
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    shuffle=False
)

# -----------------------------
# Load Test Dataset
# -----------------------------
test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_PATH,
    labels="inferred",
    label_mode="binary",
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    shuffle=False
)

# -----------------------------
# Display Information
# -----------------------------
print("\nClass Names:")
print(train_dataset.class_names)

print("\nDataset Loaded Successfully!")

for images, labels in train_dataset.take(1):
    print("\nImage Batch Shape:", images.shape)
    print("Label Batch Shape:", labels.shape)