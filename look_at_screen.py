import cv2
import mediapipe as mp
import numpy as np
import pygame
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"

CALIBRATION_FRAMES = 60
POST_CALIBRATION_GRACE_FRAMES = 15

HORIZONTAL_THRESHOLD = 0.12
VERTICAL_THRESHOLD = 0.12

AWAY_CONFIRM_FRAMES = 4
FORWARD_CONFIRM_FRAMES = 4

LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
NOSE_TIP = 1
CHIN = 152
DOT_POINTS = [LEFT_EYE_OUTER, RIGHT_EYE_OUTER, NOSE_TIP, CHIN]

BEEP_FREQUENCY = 1500
BEEP_DURATION = 0.08
BEEP_INTERVAL = 0.25
SAMPLE_RATE = 44100


def draw_face_points(frame, landmarks, w, h):
    for idx in DOT_POINTS:
        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)


def get_forward_vector(matrix4x4):
    matrix = np.array(matrix4x4, dtype=np.float32).reshape(4, 4)
    rotation = matrix[:3, :3]

    forward = rotation[:, 2]
    forward /= np.linalg.norm(forward) + 1e-6

    return float(forward[0]), float(forward[1]), float(forward[2])


def make_beep_sound(frequency=BEEP_FREQUENCY, duration=BEEP_DURATION, sample_rate=SAMPLE_RATE):
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    wave = 0.35 * np.sin(2 * np.pi * frequency * t)

    fade_len = max(1, int(0.01 * sample_rate))
    envelope = np.ones_like(wave)
    envelope[:fade_len] = np.linspace(0, 1, fade_len)
    envelope[-fade_len:] = np.linspace(1, 0, fade_len)
    wave *= envelope

    audio = np.int16(wave * 32767)
    stereo = np.column_stack((audio, audio))

    return pygame.sndarray.make_sound(stereo)


def main():
    pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=256)
    pygame.init()
    pygame.mixer.init()

    beep_sound = make_beep_sound()
    beep_channel = pygame.mixer.Channel(0)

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

    last_beep_time = 0.0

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

        should_beep_now = False
        text_state = ""
        text_color = (255, 255, 255)

        has_face = bool(result.face_landmarks)
        has_matrix = bool(result.facial_transformation_matrixes)

        if has_face and has_matrix:
            landmarks = result.face_landmarks[0]
            draw_face_points(frame, landmarks, w, h)

            matrix4x4 = result.facial_transformation_matrixes[0]
            fx, fy, fz = get_forward_vector(matrix4x4)

            if baseline_fx is None:
                calibration_fx.append(fx)
                calibration_fy.append(fy)

                samples = len(calibration_fx)

                text_state = f"Calibrating... {samples}/{CALIBRATION_FRAMES}"
                text_color = (0, 255, 255)

                cv2.putText(
                    frame,
                    text_state,
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    text_color,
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

                if samples >= CALIBRATION_FRAMES:
                    baseline_fx = float(np.mean(calibration_fx))
                    baseline_fy = float(np.mean(calibration_fy))
                    looking_away = False
                    away_frames = 0
                    forward_frames = 0
                    post_calibration_frames_left = POST_CALIBRATION_GRACE_FRAMES
                    last_beep_time = time.time()

            else:
                dx = fx - baseline_fx
                dy = fy - baseline_fy

                current_away = (
                    abs(dx) > HORIZONTAL_THRESHOLD or
                    abs(dy) > VERTICAL_THRESHOLD
                )

                if current_away:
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
                    should_beep_now = False
                else:
                    should_beep_now = current_away

                if looking_away:
                    text_state = "Looking away"
                    text_color = (0, 0, 255)
                else:
                    text_state = "Looking at screen"
                    text_color = (0, 255, 0)

                cv2.putText(
                    frame,
                    text_state,
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    text_color,
                    2
                )

        else:
            away_frames = 0
            forward_frames = 0

            if baseline_fx is None:
                text_state = "Face needed for calibration"
                text_color = (0, 0, 255)
                should_beep_now = False
            else:
                looking_away = True
                text_state = "No face detected"
                text_color = (0, 0, 255)
                should_beep_now = True

            cv2.putText(
                frame,
                text_state,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                text_color,
                2
            )

        now = time.time()

        if should_beep_now:
            if now - last_beep_time >= BEEP_INTERVAL:
                beep_channel.play(beep_sound)
                last_beep_time = now
        else:
            last_beep_time = now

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
            last_beep_time = 0.0
            beep_channel.stop()

    beep_channel.stop()
    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()
    pygame.quit()


if __name__ == "__main__":
    main()