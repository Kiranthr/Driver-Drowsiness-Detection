import matplotlib.pyplot as plt
import tensorflow as tf

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 16

train_ds = tf.keras.utils.image_dataset_from_directory(
    "data/data/MRL/data/train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    label_mode="binary",
    shuffle=True,
    seed=42
)

class_names = train_ds.class_names

plt.figure(figsize=(10, 10))

for images, labels in train_ds.take(1):
    for i in range(16):
        ax = plt.subplot(4, 4, i + 1)

        plt.imshow(images[i].numpy().astype("uint8").squeeze(), cmap="gray")

        label = int(labels[i].numpy()[0])

        plt.title(class_names[label])

        plt.axis("off")

plt.tight_layout()
plt.show()