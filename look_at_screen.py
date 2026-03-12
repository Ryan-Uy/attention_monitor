import cv2
import mediapipe as mp
import numpy as np
import pygame
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"
SOUND_PATH = "sound.wav"

LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
NOSE_TIP = 1
CHIN = 152

# First ~2 seconds are used to learn your neutral "looking at screen" position
CALIBRATION_FRAMES = 60

# How far from your calibrated neutral position counts as "looking away"
HORIZONTAL_THRESHOLD = 0.10
VERTICAL_THRESHOLD = 0.12

# Require a few frames before switching states to reduce flicker
AWAY_CONFIRM_FRAMES = 4
FORWARD_CONFIRM_FRAMES = 4


def draw_face_points(frame, landmarks, w, h):
    points = [LEFT_EYE_OUTER, RIGHT_EYE_OUTER, NOSE_TIP, CHIN]
    for idx in points:
        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)


def get_face_offsets(landmarks):
    left_eye = landmarks[LEFT_EYE_OUTER]
    right_eye = landmarks[RIGHT_EYE_OUTER]
    nose = landmarks[NOSE_TIP]
    chin = landmarks[CHIN]

    eye_center_x = (left_eye.x + right_eye.x) / 2.0
    eye_center_y = (left_eye.y + right_eye.y) / 2.0

    face_width = abs(right_eye.x - left_eye.x) + 1e-6
    face_height = abs(chin.y - eye_center_y) + 1e-6

    # Left/right head turn
    offset_x = (nose.x - eye_center_x) / face_width

    # Up/down head tilt proxy
    offset_y = (nose.y - eye_center_y) / face_height

    return offset_x, offset_y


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

    calibration_samples_x = []
    calibration_samples_y = []
    baseline_x = None
    baseline_y = None

    looking_away = True
    away_frames = 0
    forward_frames = 0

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

            offset_x, offset_y = get_face_offsets(landmarks)

            # Calibration phase
            if baseline_x is None or baseline_y is None:
                calibration_samples_x.append(offset_x)
                calibration_samples_y.append(offset_y)

                samples_collected = len(calibration_samples_x)

                if samples_collected >= CALIBRATION_FRAMES:
                    baseline_x = float(np.mean(calibration_samples_x))
                    baseline_y = float(np.mean(calibration_samples_y))

                cv2.putText(
                    frame,
                    f"Calibrating... {samples_collected}/{CALIBRATION_FRAMES}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "Look at the screen naturally",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

                should_play_sound = False

            else:
                dx = offset_x - baseline_x
                dy = offset_y - baseline_y

                currently_away = (
                    abs(dx) > HORIZONTAL_THRESHOLD or
                    abs(dy) > VERTICAL_THRESHOLD
                )

                if currently_away:
                    away_frames += 1
                    forward_frames = 0
                    if away_frames >= AWAY_CONFIRM_FRAMES:
                        looking_away = True
                else:
                    forward_frames += 1
                    away_frames = 0
                    if forward_frames >= FORWARD_CONFIRM_FRAMES:
                        looking_away = False

                should_play_sound = looking_away

                if looking_away:
                    status = "Looking away"
                    color = (0, 0, 255)
                else:
                    status = "Looking at screen"
                    color = (0, 255, 0)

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
                    f"dx: {dx:.3f}   dy: {dy:.3f}",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2
                )

        else:
            away_frames = 0
            forward_frames = 0
            looking_away = True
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

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break

        # Press r to recalibrate while running
        if key == ord('r'):
            calibration_samples_x = []
            calibration_samples_y = []
            baseline_x = None
            baseline_y = None
            away_frames = 0
            forward_frames = 0
            looking_away = True

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.music.stop()
    pygame.mixer.quit()


if __name__ == "__main__":
    main()