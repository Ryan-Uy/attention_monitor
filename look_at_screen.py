import cv2
import mediapipe as mp
import numpy as np
import pygame
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"
SOUND_PATH = "sound.wav"

CALIBRATION_FRAMES = 60
POST_CALIBRATION_GRACE_FRAMES = 15

HORIZONTAL_THRESHOLD = 0.12
VERTICAL_THRESHOLD = 0.12

AWAY_CONFIRM_FRAMES = 4
FORWARD_CONFIRM_FRAMES = 4

# Dots to draw
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
NOSE_TIP = 1
CHIN = 152
DOT_POINTS = [LEFT_EYE_OUTER, RIGHT_EYE_OUTER, NOSE_TIP, CHIN]


def draw_face_points(frame, landmarks, w, h):
    for idx in DOT_POINTS:
        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)


def get_forward_vector(matrix4x4):
    matrix = np.array(matrix4x4, dtype=np.float32).reshape(4, 4)
    rotation = matrix[:3, :3]

    forward = rotation[:, 2]
    norm = np.linalg.norm(forward) + 1e-6
    forward = forward / norm

    return float(forward[0]), float(forward[1]), float(forward[2])


def main():
    pygame.mixer.init()
    pygame.mixer.music.load(SOUND_PATH)
    pygame.mixer.music.play(-1)
    pygame.mixer.music.set_volume(0.0)

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_facial_transformation_matrixes=True
    )

    detector = vision.FaceLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)

    frame_count = 0

    calibration_fx = []
    calibration_fy = []
    baseline_fx = None
    baseline_fy = None

    looking_away = False
    away_frames = 0
    forward_frames = 0
    post_calibration_frames_left = 0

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

        should_play_sound = False

        has_face = bool(result.face_landmarks)
        has_matrix = bool(result.facial_transformation_matrixes)

        if has_face and has_matrix:
            landmarks = result.face_landmarks[0]
            draw_face_points(frame, landmarks, w, h)

            matrix4x4 = result.facial_transformation_matrixes[0]
            fx, fy, fz = get_forward_vector(matrix4x4)

            if baseline_fx is None or baseline_fy is None:
                calibration_fx.append(fx)
                calibration_fy.append(fy)

                samples_collected = len(calibration_fx)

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

                if samples_collected >= CALIBRATION_FRAMES:
                    baseline_fx = float(np.mean(calibration_fx))
                    baseline_fy = float(np.mean(calibration_fy))

                    looking_away = False
                    away_frames = 0
                    forward_frames = 0
                    post_calibration_frames_left = POST_CALIBRATION_GRACE_FRAMES

                should_play_sound = False

            else:
                dx = fx - baseline_fx
                dy = fy - baseline_fy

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

                if post_calibration_frames_left > 0:
                    post_calibration_frames_left -= 1
                    should_play_sound = False
                else:
                    should_play_sound = looking_away

                cv2.putText(
                    frame,
                    "Looking away" if looking_away else "Looking at screen",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255) if looking_away else (0, 255, 0),
                    2
                )

        else:
            away_frames = 0
            forward_frames = 0

            if baseline_fx is None or baseline_fy is None:
                should_play_sound = False

                cv2.putText(
                    frame,
                    "No face detected",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "Face needed for calibration",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )
            else:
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

        if key == ord("r"):
            calibration_fx = []
            calibration_fy = []
            baseline_fx = None
            baseline_fy = None
            away_frames = 0
            forward_frames = 0
            looking_away = False
            post_calibration_frames_left = 0
            pygame.mixer.music.set_volume(0.0)

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.music.stop()
    pygame.mixer.quit()


if __name__ == "__main__":
    main()