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

LOOK_AWAY_BEEP_DELAY = 0.5
FATIGUE_SECONDS = 1.5

NORMAL_BEEP_FREQUENCY = 1500
NORMAL_BEEP_DURATION = 0.08
NORMAL_BEEP_INTERVAL = 0.55

FATIGUE_BEEP_FREQUENCY = 2200
FATIGUE_BEEP_DURATION = 0.12
FATIGUE_BEEP_INTERVAL = 0.18

SAMPLE_RATE = 44100

LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
NOSE_TIP = 1
CHIN = 152

HEAD_DOT_POINTS = [LEFT_EYE_OUTER, RIGHT_EYE_OUTER, NOSE_TIP, CHIN]

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

EYE_OPEN_THRESHOLD = 0.22


def draw_head_points(frame, landmarks, w, h):
    for idx in HEAD_DOT_POINTS:
        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)


def draw_eye_points(frame, landmarks, eye_indices, w, h):
    for idx in eye_indices:
        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)
        cv2.circle(frame, (x, y), 2, (255, 255, 0), -1)


def get_forward_vector(matrix4x4):
    matrix = np.array(matrix4x4, dtype=np.float32).reshape(4, 4)
    rotation = matrix[:3, :3]

    forward = rotation[:, 2]
    forward /= np.linalg.norm(forward) + 1e-6

    return float(forward[0]), float(forward[1]), float(forward[2])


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


def make_beep_sound(frequency, duration, sample_rate=SAMPLE_RATE):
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

    normal_beep = make_beep_sound(NORMAL_BEEP_FREQUENCY, NORMAL_BEEP_DURATION)
    fatigue_beep = make_beep_sound(FATIGUE_BEEP_FREQUENCY, FATIGUE_BEEP_DURATION)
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

    look_away_start = None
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

        should_beep_now = False
        fatigue_alarm = False
        text_state = ""
        text_color = (255, 255, 255)

        current_look_away_duration = 0.0
        current_eyes_closed_duration = 0.0

        has_face = bool(result.face_landmarks)
        has_matrix = bool(result.facial_transformation_matrixes)

        if has_face and has_matrix:
            landmarks = result.face_landmarks[0]

            draw_head_points(frame, landmarks, w, h)
            draw_eye_points(frame, landmarks, LEFT_EYE, w, h)
            draw_eye_points(frame, landmarks, RIGHT_EYE, w, h)

            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            avg_ear = (left_ear + right_ear) / 2.0
            eyes_open = avg_ear > EYE_OPEN_THRESHOLD

            now = time.time()

            if eyes_open:
                eyes_closed_start = None
                current_eyes_closed_duration = 0.0
            else:
                if eyes_closed_start is None:
                    eyes_closed_start = now
                current_eyes_closed_duration = now - eyes_closed_start

                if current_eyes_closed_duration >= FATIGUE_SECONDS:
                    fatigue_alarm = True

            matrix4x4 = result.facial_transformation_matrixes[0]
            fx, fy, fz = get_forward_vector(matrix4x4)

            if baseline_fx is None:
                calibration_fx.append(fx)
                calibration_fy.append(fy)

                samples = len(calibration_fx)

                cv2.putText(
                    frame,
                    f"Calibrating... {samples}/{CALIBRATION_FRAMES}",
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

                if samples >= CALIBRATION_FRAMES:
                    baseline_fx = float(np.mean(calibration_fx))
                    baseline_fy = float(np.mean(calibration_fy))
                    looking_away = False
                    away_frames = 0
                    forward_frames = 0
                    post_calibration_frames_left = POST_CALIBRATION_GRACE_FRAMES
                    last_beep_time = now
                    look_away_start = None
                    eyes_closed_start = None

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

                if current_away:
                    if look_away_start is None:
                        look_away_start = now
                    current_look_away_duration = now - look_away_start
                else:
                    look_away_start = None
                    current_look_away_duration = 0.0

                if post_calibration_frames_left > 0:
                    post_calibration_frames_left -= 1
                    should_beep_now = False
                else:
                    should_beep_now = fatigue_alarm or (
                        current_away and current_look_away_duration >= LOOK_AWAY_BEEP_DELAY
                    )

                if fatigue_alarm:
                    text_state = "Fatigue detected"
                    text_color = (0, 0, 255)
                elif looking_away:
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

                cv2.putText(
                    frame,
                    f"Looking away: {current_look_away_duration:.1f}s",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Eyes closed: {current_eyes_closed_duration:.1f}s",
                    (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

        else:
            away_frames = 0
            forward_frames = 0
            look_away_start = None
            eyes_closed_start = None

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
            if fatigue_alarm:
                if now - last_beep_time >= FATIGUE_BEEP_INTERVAL:
                    beep_channel.play(fatigue_beep)
                    last_beep_time = now
            else:
                if now - last_beep_time >= NORMAL_BEEP_INTERVAL:
                    beep_channel.play(normal_beep)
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
            look_away_start = None
            eyes_closed_start = None
            beep_channel.stop()

    beep_channel.stop()
    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()
    pygame.quit()


if __name__ == "__main__":
    main()