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

CALIBRATION_FRAMES = 60

HORIZONTAL_THRESHOLD = 0.10
VERTICAL_THRESHOLD = 0.12

AWAY_CONFIRM_FRAMES = 4
FORWARD_CONFIRM_FRAMES = 4

POST_CALIBRATION_GRACE_FRAMES = 15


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

    left_eye_pt = np.array([left_eye.x, left_eye.y], dtype=np.float32)
    right_eye_pt = np.array([right_eye.x, right_eye.y], dtype=np.float32)
    nose_pt = np.array([nose.x, nose.y], dtype=np.float32)
    chin_pt = np.array([chin.x, chin.y], dtype=np.float32)

    eye_center = (left_eye_pt + right_eye_pt) / 2.0

    # Compute roll angle from the eye line
    eye_vector = right_eye_pt - left_eye_pt
    angle = np.arctan2(eye_vector[1], eye_vector[0])

    # Rotate everything by -angle so the eyes become horizontal
    cos_a = np.cos(-angle)
    sin_a = np.sin(-angle)

    rot_matrix = np.array([
        [cos_a, -sin_a],
        [sin_a,  cos_a]
    ], dtype=np.float32)

    left_eye_rot = rot_matrix @ (left_eye_pt - eye_center)
    right_eye_rot = rot_matrix @ (right_eye_pt - eye_center)
    nose_rot = rot_matrix @ (nose_pt - eye_center)
    chin_rot = rot_matrix @ (chin_pt - eye_center)

    face_width = np.linalg.norm(right_eye_rot - left_eye_rot) + 1e-6
    face_height = abs(chin_rot[1]) + 1e-6

    offset_x = nose_rot[0] / face_width
    offset_y = nose_rot[1] / face_height

    return float(offset_x), float(offset_y)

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

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            draw_face_points(frame, landmarks, w, h)

            offset_x, offset_y = get_face_offsets(landmarks)

            # Calibration
            if baseline_x is None or baseline_y is None:
                calibration_samples_x.append(offset_x)
                calibration_samples_y.append(offset_y)

                samples_collected = len(calibration_samples_x)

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
                    baseline_x = float(np.mean(calibration_samples_x))
                    baseline_y = float(np.mean(calibration_samples_y))

                    looking_away = False
                    away_frames = 0
                    forward_frames = 0
                    post_calibration_frames_left = POST_CALIBRATION_GRACE_FRAMES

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

            if baseline_x is None or baseline_y is None:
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

        if key == ord('r'):
            calibration_samples_x = []
            calibration_samples_y = []
            baseline_x = None
            baseline_y = None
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