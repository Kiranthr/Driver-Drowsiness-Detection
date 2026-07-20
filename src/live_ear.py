import cv2
import mediapipe as mp
from ear import calculate_ear

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        h, w, _ = frame.shape

        for face_landmarks in results.multi_face_landmarks:

            left_eye = []
            right_eye = []

            for idx in LEFT_EYE:
                landmark = face_landmarks.landmark[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                left_eye.append((x, y))

            for idx in RIGHT_EYE:
                landmark = face_landmarks.landmark[idx]
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                right_eye.append((x, y))

            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)

            ear = (left_ear + right_ear) / 2
            THRESHOLD = 0.21

            if ear < THRESHOLD:
              cv2.putText(
              frame,
              "EYES CLOSED",
               (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                  1,
                  (0, 0, 255),
                 2
                )
            else:
               cv2.putText(
               frame,
               "EYES OPEN",
                (30, 80),
                 cv2.FONT_HERSHEY_SIMPLEX,
                 1,
                (0, 255, 0),
                 2
                )
               cv2.putText(
                frame,
                f"EAR : {ear:.3f}",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            for point in left_eye + right_eye:
                cv2.circle(frame, point, 2, (0, 0, 255), -1)

    cv2.imshow("Live EAR", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()