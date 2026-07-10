import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# --- CONFIGURATION ---
CAM_WIDTH, CAM_HEIGHT = 640, 480
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

SMOOTHING_FACTOR = 5
MARGIN = 100

CLICK_THRESHOLD = 30
GRAB_THRESHOLD = 60
CLICK_COOLDOWN = 0.5

EXTENDED_THRESHOLD = 60
FOLDED_THRESHOLD = 35

ZOOM_SENSITIVITY = 20
ZOOM_DELTA_THRESHOLD = 8
ZOOM_COOLDOWN = 0.15

ROTATE_TILT_THRESHOLD = 20

# Optional: avoid pyautogui fail-safe from sudden corner jumps
pyautogui.FAILSAFE = False

MODEL_URL = "https://storage.googleapis.com/mediapipe-assets/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


prev_x, prev_y = 0.0, 0.0
menu_active = False
last_click_time = 0.0
last_zoom_time = 0.0
prev_wrist_dist = None


def calculate_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def get_landmark_coords(landmarks, frame_shape):
    h, w, _ = frame_shape
    coords = []
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        coords.append([cx, cy])
    return coords


def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))


def draw_status_panel(img, lines):
    if not lines:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    padding = 10
    line_height = 18

    x = CAM_WIDTH - 260
    y = CAM_HEIGHT - (line_height * len(lines)) - padding
    x = clamp(x, 0, CAM_WIDTH - 1)
    y = clamp(y, 0, CAM_HEIGHT - 1)

    for i, text in enumerate(lines):
        pos = (x, y + i * line_height)
        cv2.putText(img, text, pos, font, scale, (255, 255, 255), thickness)


def draw_radial_menu(img, center):
    cx, cy = center
    radius = 80
    cv2.circle(img, (cx, cy), radius, (200, 200, 200), 2)

    items = [
        (0, "ZOOM"),
        (90, "ROTATE"),
        (180, "RESET"),
        (270, "LOCK"),
    ]

    for angle_deg, label in items:
        angle_rad = math.radians(angle_deg)
        x = int(cx + radius * math.cos(angle_rad))
        y = int(cy - radius * math.sin(angle_rad))
        cv2.circle(img, (x, y), 18, (80, 80, 80), -1)
        cv2.putText(img, label, (x - 25, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


def draw_hand_skeleton(img, coords, color):
    for start, end in HAND_CONNECTIONS:
        cv2.line(img, tuple(coords[start]), tuple(coords[end]), color, 2)
    for x, y in coords:
        cv2.circle(img, (x, y), 2, color, -1)


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(f"Failed to download model: {exc}") from exc


def main():
    global prev_x, prev_y, menu_active, last_click_time, last_zoom_time, prev_wrist_dist

    ensure_model()
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    print("System Started.")
    print("LEFT HAND = Primary (Cursor)")
    print("RIGHT HAND = Secondary (Actions/Menu)")

    while True:
        success, img = cap.read()
        if not success:
            break

        # Mirror view so motion feels natural
        img = cv2.flip(img, 1)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        results = landmarker.detect(mp_image)

        primary_hand = None
        secondary_hand = None

        if results.hand_landmarks:
            for idx, hand_landmarks in enumerate(results.hand_landmarks):
                label = None
                if results.handedness and len(results.handedness) > idx and results.handedness[idx]:
                    category = results.handedness[idx][0]
                    label = getattr(category, "category_name", None) or getattr(category, "display_name", None)

                coords = get_landmark_coords(hand_landmarks, img.shape)

                # On a mirrored frame, MediaPipe's "Right" label usually maps to the user's LEFT hand.
                if label == "Right":
                    primary_hand = hand_landmarks
                    draw_hand_skeleton(img, coords, (0, 255, 0))
                else:
                    secondary_hand = hand_landmarks
                    draw_hand_skeleton(img, coords, (0, 0, 255))

        # ---------------------------------------------------------
        # 1. PRIMARY HAND LOGIC (LEFT HAND - CURSOR)
        # ---------------------------------------------------------
        if primary_hand:
            p_coords = get_landmark_coords(primary_hand, img.shape)

            # Track Index Finger Tip (Landmark 8)
            ix, iy = p_coords[8]

            # Map to screen size with margins
            x_screen = np.interp(ix, (MARGIN, CAM_WIDTH - MARGIN), (0, SCREEN_WIDTH))
            y_screen = np.interp(iy, (MARGIN, CAM_HEIGHT - MARGIN), (0, SCREEN_HEIGHT))
            x_screen = clamp(x_screen, 0, SCREEN_WIDTH - 1)
            y_screen = clamp(y_screen, 0, SCREEN_HEIGHT - 1)

            # Smoothing with sensitivity=60, plus deadzone to prevent drift on stop
            cursor_sensitivity = 60.0
            dx = x_screen - prev_x
            dy = y_screen - prev_y
            dist = math.hypot(dx, dy)

            deadzone = 2.5
            if dist < deadzone:
                curr_x, curr_y = prev_x, prev_y
            else:
                base_alpha = clamp(cursor_sensitivity / 100.0, 0.2, 0.9)
                boost = clamp(dist / 200.0, 0.0, 0.5)
                alpha = clamp(base_alpha + boost, 0.2, 1.0)
                curr_x = prev_x + dx * alpha
                curr_y = prev_y + dy * alpha

            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            cv2.circle(img, (ix, iy), 8, (0, 255, 255), -1)

        # ---------------------------------------------------------
        # 2. SECONDARY HAND LOGIC (RIGHT HAND - ACTIONS)
        # ---------------------------------------------------------
        status_lines = []
        mode_label = "CURSOR MODE"
        if secondary_hand:
            s_coords = get_landmark_coords(secondary_hand, img.shape)

            # Distances for gestures
            dist_4_8 = calculate_distance(s_coords[4], s_coords[8])
            dist_8_12 = calculate_distance(s_coords[8], s_coords[12])
            dist_12_16 = calculate_distance(s_coords[12], s_coords[16])
            dist_4_20 = calculate_distance(s_coords[4], s_coords[20])

            # Fingertip distances to wrist for pose checks
            tips = [4, 8, 12, 16, 20]
            tip_dists = {t: calculate_distance(s_coords[t], s_coords[0]) for t in tips}
            is_open_palm = all(tip_dists[t] > EXTENDED_THRESHOLD for t in tips)
            is_v_sign = (
                tip_dists[8] > EXTENDED_THRESHOLD
                and tip_dists[12] > EXTENDED_THRESHOLD
                and tip_dists[16] < FOLDED_THRESHOLD
                and tip_dists[20] < FOLDED_THRESHOLD
            )
            is_lock = dist_4_20 < CLICK_THRESHOLD

            status_lines = [
                f"d4-8: {dist_4_8:.1f}",
                f"d8-12: {dist_8_12:.1f}",
                f"d12-16: {dist_12_16:.1f}",
                f"d4-20: {dist_4_20:.1f}",
                f"w8: {tip_dists[8]:.1f}",
                f"w12: {tip_dists[12]:.1f}",
                f"w16: {tip_dists[16]:.1f}",
                f"w20: {tip_dists[20]:.1f}",
                f"v-sign: {'YES' if is_v_sign else 'NO'}",
                f"lock: {'YES' if is_lock else 'NO'}",
            ]

            # Priority 1: LOCK
            if is_lock:
                mode_label = "LOCKED"
                cv2.putText(img, "LOCKED", (CAM_WIDTH - 200, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                menu_active = False
                prev_wrist_dist = None
            else:
                # Priority 2: MENU (V-sign)
                if is_v_sign:
                    menu_active = True
                    mode_label = "MENU ACTIVE"
                    cv2.putText(img, "MENU ACTIVE", (CAM_WIDTH - 230, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
                    draw_radial_menu(img, tuple(s_coords[0]))

                    # Rotate (V-sign tilt)
                    if s_coords[8][0] < s_coords[12][0] - ROTATE_TILT_THRESHOLD:
                        cv2.putText(img, "ROTATING", (CAM_WIDTH - 200, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    elif s_coords[8][0] > s_coords[12][0] + ROTATE_TILT_THRESHOLD:
                        cv2.putText(img, "ROTATING", (CAM_WIDTH - 200, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                    # Zoom (Dual Hand) while menu is active
                    if primary_hand:
                        p_coords = get_landmark_coords(primary_hand, img.shape)
                        wrist_dist = calculate_distance(p_coords[0], s_coords[0])
                        cv2.line(img, tuple(p_coords[0]), tuple(s_coords[0]), (255, 255, 0), 3)

                        if prev_wrist_dist is None:
                            prev_wrist_dist = wrist_dist

                        delta = wrist_dist - prev_wrist_dist
                        now = time.time()
                        if abs(delta) > ZOOM_DELTA_THRESHOLD and (now - last_zoom_time) > ZOOM_COOLDOWN:
                            if delta > 0:
                                pyautogui.scroll(ZOOM_SENSITIVITY)
                                cv2.putText(img, "ZOOM IN", (CAM_WIDTH - 200, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                            else:
                                pyautogui.scroll(-ZOOM_SENSITIVITY)
                                cv2.putText(img, "ZOOM OUT", (CAM_WIDTH - 200, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                            last_zoom_time = now

                        prev_wrist_dist = wrist_dist
                else:
                    menu_active = False
                    prev_wrist_dist = None

                    # Priority 3: RESET (open palm)
                    if is_open_palm:
                        cv2.putText(img, "RESET", (CAM_WIDTH - 200, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                    else:
                        # Priority 4: CLICKS
                        current_time = time.time()
                        if current_time - last_click_time > CLICK_COOLDOWN:
                            if dist_4_8 < CLICK_THRESHOLD and dist_8_12 < CLICK_THRESHOLD and dist_12_16 < CLICK_THRESHOLD:
                                pyautogui.doubleClick()
                                last_click_time = current_time
                                cv2.putText(img, "DOUBLE CLICK", (CAM_WIDTH - 250, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                            elif dist_4_8 < CLICK_THRESHOLD and dist_8_12 < CLICK_THRESHOLD:
                                pyautogui.rightClick()
                                last_click_time = current_time
                                cv2.putText(img, "RIGHT CLICK", (CAM_WIDTH - 250, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                            elif dist_4_8 < CLICK_THRESHOLD:
                                pyautogui.click()
                                last_click_time = current_time
                                cv2.putText(img, "LEFT CLICK", (CAM_WIDTH - 250, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Mode indicator
        cv2.putText(img, mode_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        draw_status_panel(img, status_lines)

        cv2.imshow("Hand Control", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
