import cv2
import numpy as np
import tensorflow as tf

from src.config import MODEL_PATH, IMAGE_SIZE

model = tf.keras.models.load_model(MODEL_PATH)


def predict_eye(eye_image):

    eye = cv2.cvtColor(eye_image, cv2.COLOR_BGR2GRAY)

    eye = cv2.resize(eye, IMAGE_SIZE)

    eye = np.expand_dims(eye, axis=-1)

    eye = np.expand_dims(eye, axis=0)

    prediction = model.predict(eye, verbose=0)[0][0]

    if prediction >= 0.5:
        return "Sleepy", prediction

    return "Awake", 1 - prediction