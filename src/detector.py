import cv2
import mediapipe as mp

from src.ear import calculate_ear
from src.mar import calculate_mar
from src.eye_detector import predict_eye
from src.alarm import start_alarm, stop_alarm
from src.drowsiness_score import calculate_drowsiness_score
from src.head_pose import estimate_head_pose
import time
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# -----------------------------
# Eye Landmarks
# -----------------------------

# CNN crop landmarks
LEFT_EYE_BOX = [33, 133]
RIGHT_EYE_BOX = [362, 263]

# EAR landmarks
LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]

# Mouth landmarks
MOUTH = [
    61,
    81,
    13,
    311,
    291,
    308,
    14,
    178
]


EAR_THRESHOLD = 0.22
MAR_THRESHOLD = 0.65

sleep_start_time=None

def process_frame(frame):

    global sleep_start_time
    status = "AWAKE"
    elapsed=0

    status_color = (0, 255, 0)
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    eyes_detected = 0
    sleepy_eyes = 0

    ear = 0
    mar = 0
    drowsiness_score = 0
    pitch = 0.0
    yaw = 0.0
    roll = 0.0
    looking_away = False
    if results.multi_face_landmarks:

        face_landmarks = results.multi_face_landmarks[0]

        h, w, _ = frame.shape

        # -----------------------------
        # EAR
        # -----------------------------

        left_eye_points = []
        right_eye_points = []

        for idx in LEFT_EYE_EAR:

            x = int(face_landmarks.landmark[idx].x * w)
            y = int(face_landmarks.landmark[idx].y * h)

            left_eye_points.append((x, y))

        for idx in RIGHT_EYE_EAR:

            x = int(face_landmarks.landmark[idx].x * w)
            y = int(face_landmarks.landmark[idx].y * h)

            right_eye_points.append((x, y))

        left_ear = calculate_ear(left_eye_points)
        right_ear = calculate_ear(right_eye_points)

        ear = (left_ear + right_ear) / 2

        # -----------------------------
        # MAR
        # -----------------------------

        mouth_points = []

        for idx in MOUTH:

            x = int(face_landmarks.landmark[idx].x * w)
            y = int(face_landmarks.landmark[idx].y * h)

            mouth_points.append((x, y))

        mar = calculate_mar(mouth_points)
        pitch, yaw, roll = estimate_head_pose(
           face_landmarks,
          frame
        )

        # -----------------------------
        # CNN Eye Detection
        # -----------------------------

                # -----------------------------
        # CNN Eye Detection
        # -----------------------------

        for eye_points in [LEFT_EYE_BOX, RIGHT_EYE_BOX]:

            x1 = int(face_landmarks.landmark[eye_points[0]].x * w)
            y1 = int(face_landmarks.landmark[eye_points[0]].y * h)

            x2 = int(face_landmarks.landmark[eye_points[1]].x * w)
            y2 = int(face_landmarks.landmark[eye_points[1]].y * h)

            padding = 20

            xmin = max(0, min(x1, x2) - padding)
            xmax = min(w, max(x1, x2) + padding)

            ymin = max(0, min(y1, y2) - padding)
            ymax = min(h, max(y1, y2) + padding)

            eye = frame[ymin:ymax, xmin:xmax]

            if eye.size == 0:
                continue

            label, confidence = predict_eye(eye)

            eyes_detected += 1

            if label == "Sleepy":
                sleepy_eyes += 1
                color = (0, 0, 255)
            else:
                color = (0, 255, 0)

            cv2.rectangle(
                frame,
                (xmin, ymin),
                (xmax, ymax),
                color,
                2
            )

            cv2.putText(
                frame,
                f"{label} {confidence:.2f}",
                (xmin, ymin - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        # -----------------------------
        # Head Pose
        # -----------------------------

       
        looking_away = False

        if abs(yaw) > 20:
            looking_away = True

        if pitch > 20:
            looking_away = True

    # -----------------------------
    # Drowsiness Score
    # -----------------------------

    drowsiness_score = calculate_drowsiness_score(
        sleepy_eyes,
        ear,
        mar,
        looking_away
     )

    # -----------------------------
    # Counter Logic
    # -----------------------------

    # -----------------------------
# Eye Closure Timer
# -----------------------------

    if ear < EAR_THRESHOLD:

      print("Eyes Closed")

      if sleep_start_time is None:
        sleep_start_time = time.time()

      elapsed = time.time() - sleep_start_time

    else:

      print("Eyes Open")

      sleep_start_time = None
      elapsed = 0
    print(
     f"Elapsed={elapsed:.2f}, "
     f"Sleepy={sleepy_eyes}, "
     f"EAR={ear:.3f}, "
     f"MAR={mar:.3f}"
     )
    # -----------------------------
    # Console Output
    # -----------------------------

    print(
        f"Eyes:{eyes_detected} | "
        f"Sleepy:{sleepy_eyes} | "
        f"EAR:{ear:.3f} | "
        f"MAR:{mar:.3f} | "
        f"Pitch:{pitch:.1f} | "
        f"Yaw:{yaw:.1f} | "
        f"Score:{drowsiness_score}% | "
     )

    # -----------------------------
    # Driver Status
    # -----------------------------

    if drowsiness_score >= 80:

        status = "CRITICAL"
        status_color = (0, 0, 255)

    elif drowsiness_score >= 50:

        status = "WARNING"
        status_color = (0, 165, 255)

    else:

        status = "AWAKE"
        status_color = (0, 255, 0)

    # -----------------------------
    # Alarm
    # -----------------------------

    if elapsed >= 3:
      start_alarm()
    else:
      stop_alarm()

    # -----------------------------
    # Display
    # -----------------------------

    cv2.putText(
        frame,
        f"Status : {status}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        status_color,
        2
     )

    

    cv2.putText(
        frame,
        f"EAR : {ear:.3f}",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
     )

    cv2.putText(
        frame,
        f"MAR : {mar:.3f}",
        (20,160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
     )

    cv2.putText(
        frame,
        f"Sleepy Eyes : {sleepy_eyes}",
        (20,200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,255),
        2
     )

    cv2.putText(
        frame,
        f"Drowsiness Score : {drowsiness_score}%",
        (20,240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,0,255),
        2
     )

    cv2.putText(
        frame,
        f"Pitch : {pitch:.1f}",
        (20,280),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
     )

    cv2.putText(
        frame,
        f"Yaw : {yaw:.1f}",
        (20,320),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
     )

    
    cv2.putText(
      frame,
      f"Closed Time : {elapsed:.1f}s",
      (20, 80),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.8,
     (255, 255, 0),
     2
     )
     
    return frame, {
    "status": status,
    "ear": round(ear, 3),
    "mar": round(mar, 3),
    "sleepy_eyes": sleepy_eyes,
    "score": drowsiness_score,
    "pitch": round(pitch, 2),
    "yaw": round(yaw, 2),
    "closed_time": round(elapsed, 1)
}