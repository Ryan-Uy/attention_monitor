import cv2
import mediapipe as mp
import numpy as np
import pygame
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"
SOUND_PATH = "sound.wav"

EYE_OPEN_THRESHOLD = 0.22

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = []

    for idx in eye_indices:
        x = landmarks[idx].x * w
        y = landmarks[idx].y * h
        pts.append(np.array([x, y], dtype=np.float32))

    p1, p2, p3, p4, p5, p6 = pts

    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4) + 1e-6

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def draw_eye_points(frame, landmarks, eye_indices, w, h):
    for idx in eye_indices:
        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)
        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)


def main():
    pygame.mixer.init()
    pygame.mixer.music.load(SOUND_PATH)
    pygame.mixer.music.play(-1)
    pygame.mixer.music.set_volume(0.0)

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1
    )

    detector = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)

    frame_count = 0
    eyes_closed_start = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = frame_count * 33
        frame_count += 1

        result = detector.detect_for_video(mp_image, timestamp)

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]

            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            avg_ear = (left_ear + right_ear) / 2.0

            eyes_open = avg_ear > EYE_OPEN_THRESHOLD

            draw_eye_points(frame, landmarks, LEFT_EYE, w, h)
            draw_eye_points(frame, landmarks, RIGHT_EYE, w, h)

            if eyes_open:
                eyes_closed_start = None
                pygame.mixer.music.set_volume(0.0)

            else:
                if eyes_closed_start is None:
                    eyes_closed_start = time.time()

                closed_duration = time.time() - eyes_closed_start

                if closed_duration >= 1.0:
                    pygame.mixer.music.set_volume(1.0)
                else:
                    pygame.mixer.music.set_volume(0.0)

            cv2.putText(
                frame,
                "Eyes Open" if eyes_open else "Eyes Closed",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0) if eyes_open else (0, 0, 255),
                2
            )

        else:
            pygame.mixer.music.set_volume(0.0)
            eyes_closed_start = None

            cv2.putText(
                frame,
                "No face detected",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        cv2.imshow("Eye Sound Control", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.music.stop()
    pygame.mixer.quit()


if __name__ == "__main__":
    main()