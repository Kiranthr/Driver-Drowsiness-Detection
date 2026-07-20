import cv2
import mediapipe as mp

from src.ear import calculate_ear
from src.mar import calculate_mar
from src.eye_detector import predict_eye
from src.alarm import start_alarm, stop_alarm
from src.drowsiness_score import calculate_drowsiness_score
from src.head_pose import estimate_head_pose
import time
from src.detector import process_frame

# -----------------------------
# Webcam
# -----------------------------

latest_metrics = {
    "status": "AWAKE",
    "ear": 0,
    "mar": 0,
    "sleepy_eyes": 0,
    "score": 0,
    "pitch": 0,
    "yaw": 0,
    "closed_time": 0
}

def start_webcam():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Unable to open webcam.")
        return

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Process one frame
        frame, metrics = process_frame(frame)

        # Show processed frame
        cv2.imshow(
            "Driver Drowsiness Detection",
            frame
        )

        if cv2.waitKey(1) == ord("q"):
            break

    stop_alarm()

    cap.release()

    cv2.destroyAllWindows()
def generate_frames():
    
    global latest_metrics
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        return

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame, metrics = process_frame(frame)
        latest_metrics.update(metrics)

        ret, buffer = cv2.imencode(".jpg", frame)

        if not ret:
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            buffer.tobytes() +
            b'\r\n'
        )

    cap.release()
    stop_alarm()