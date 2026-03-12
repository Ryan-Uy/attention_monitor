import cv2
import mediapipe as mp
import numpy as np
import pygame
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"
SOUND_PATH = "sound.wav"

# Landmark indices from MediaPipe face mesh
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
NOSE_TIP = 1

# How far the nose can shift from the center of the eyes
# before we decide the head is turned away.
TURN_THRESHOLD = 0.12

def draw_face_points(frame, landmarks, w, h):
    important_points = [LEFT_EYE_OUTER, RIGHT_EYE_OUTER, NOSE_TIP]

    for idx in important_points:
        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

def is_looking_forward(landmarks):
    left_eye_x = landmarks[LEFT_EYE_OUTER].x
    right_eye_x = landmarks[RIGHT_EYE_OUTER].x
    nose_x = landmarks[NOSE_TIP].x

    eye_center_x = (left_eye_x + right_eye_x) / 2.0
    face_width = abs(right_eye_x - left_eye_x) + 1e-6

    # Normalize nose offset by face width so it works at different distances
    normalized_offset = (nose_x - eye_center_x) / face_width

    looking_forward = abs(normalized_offset) < TURN_THRESHOLD
    return looking_forward, normalized_offset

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

        should_play_sound = True

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]

            draw_face_points(frame, landmarks, w, h)

            looking_forward, offset = is_looking_forward(landmarks)

            if looking_forward:
                should_play_sound = False
                status = "Looking at screen"
                color = (0, 255, 0)
            else:
                should_play_sound = True
                status = "Looking away"
                color = (0, 0, 255)

            cv2.putText(
                frame,
                status,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Turn value: {offset:.3f}",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Threshold: {TURN_THRESHOLD:.2f}",
                (30, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

        else:
            should_play_sound = True

            cv2.putText(
                frame,
                "No face detected",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        pygame.mixer.music.set_volume(1.0 if should_play_sound else 0.0)

        cv2.imshow("Attention Monitor", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.music.stop()
    pygame.mixer.quit()

if __name__ == "__main__":
    main()