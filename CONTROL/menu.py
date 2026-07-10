import math
import time

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

# --- CONFIGURATION ---
CAM_WIDTH, CAM_HEIGHT = 640, 480
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()
SMOOTHING_FACTOR = 5
CLICK_COOLDOWN = 0.5

V_SIGN_EXTENDED = 55
V_SIGN_FOLDED = 40
DEBUG_OVERLAY = True

# UI Colors (B, G, R)
COLOR_DEFAULT = (50, 50, 50)     # Dark Grey
COLOR_HOVER = (0, 200, 200)      # Yellow/Gold
COLOR_TEXT = (255, 255, 255)     # White

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

# State Variables
prev_x, prev_y = 0, 0
curr_x, curr_y = 0, 0
last_click_time = 0

# MENU STATE
MENU_OPEN = False  # The menu is hidden by default


class Button:
	def __init__(self, text, pos, size=(120, 50)):
		self.text = text
		self.pos = pos
		self.size = size
		self.rect = [pos[0], pos[1], pos[0] + size[0], pos[1] + size[1]]

	def draw(self, img, is_hovered):
		bg_color = COLOR_HOVER if is_hovered else COLOR_DEFAULT

		cv2.rectangle(
			img,
			(self.rect[0], self.rect[1]),
			(self.rect[2], self.rect[3]),
			bg_color,
			-1,
		)
		cv2.rectangle(
			img,
			(self.rect[0], self.rect[1]),
			(self.rect[2], self.rect[3]),
			(200, 200, 200),
			2,
		)
		cv2.putText(
			img,
			self.text,
			(self.pos[0] + 15, self.pos[1] + 35),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.7,
			COLOR_TEXT,
			2,
		)

	def is_hovered(self, x, y):
		return self.rect[0] < x < self.rect[2] and self.rect[1] < y < self.rect[3]


menu_buttons = [
	Button("ZOOM", (50, 80)),
	Button("ROTATE", (50, 140)),
	Button("LOCK", (50, 200)),
	Button("RESET", (50, 260)),
	Button("EXIT", (50, 320)),
]


def calculate_distance(p1, p2):
	return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def get_landmark_coords(landmarks, frame_shape):
	h, w, _ = frame_shape
	return [[int(lm.x * w), int(lm.y * h)] for lm in landmarks.landmark]


def main():
	global prev_x, prev_y, curr_x, curr_y, last_click_time, MENU_OPEN

	cap = cv2.VideoCapture(0)
	cap.set(3, CAM_WIDTH)
	cap.set(4, CAM_HEIGHT)

	print("System Ready.")
	print("RIGHT HAND V-SIGN to Open Menu.")

	while True:
		success, img = cap.read()
		if not success:
			break

		img = cv2.flip(img, 1)
		img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
		results = hands.process(img_rgb)

		primary_hand = None   # Left (Cursor)
		secondary_hand = None # Right (Action)

		if results.multi_hand_landmarks:
			for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
				label = results.multi_handedness[idx].classification[0].label
				if label == "Left":
					secondary_hand = hand_landmarks
					mp_drawing.draw_landmarks(
						img,
						hand_landmarks,
						mp_hands.HAND_CONNECTIONS,
						mp_drawing.DrawingSpec(color=(0, 0, 255)),
					)
				else:
					primary_hand = hand_landmarks
					mp_drawing.draw_landmarks(
						img,
						hand_landmarks,
						mp_hands.HAND_CONNECTIONS,
						mp_drawing.DrawingSpec(color=(0, 255, 0)),
					)

		# --- A. TRACK CURSOR (LEFT HAND) ---
		cursor_x, cursor_y = 0, 0
		if primary_hand:
			p_coords = get_landmark_coords(primary_hand, img.shape)
			cursor_x, cursor_y = p_coords[8]
			cv2.circle(img, (cursor_x, cursor_y), 10, (0, 255, 0), -1)

			# screen_x = np.interp(cursor_x, (50, CAM_WIDTH - 50), (0, SCREEN_WIDTH))
			# screen_y = np.interp(cursor_y, (50, CAM_HEIGHT - 50), (0, SCREEN_HEIGHT))
			# pyautogui.moveTo(screen_x, screen_y)

		# --- B. TRACK ACTIONS (RIGHT HAND) ---
		is_pinch = False
		is_v_sign = False
		d_index = d_middle = d_ring = d_pinky = 0.0

		if secondary_hand:
			s_coords = get_landmark_coords(secondary_hand, img.shape)
			wrist = s_coords[0]

			dist_pinch = calculate_distance(s_coords[4], s_coords[8])
			is_pinch = dist_pinch < 30

			d_index = calculate_distance(s_coords[8], wrist)
			d_middle = calculate_distance(s_coords[12], wrist)
			d_ring = calculate_distance(s_coords[16], wrist)
			d_pinky = calculate_distance(s_coords[20], wrist)

			if d_index > V_SIGN_EXTENDED and d_middle > V_SIGN_EXTENDED and d_ring < V_SIGN_FOLDED and d_pinky < V_SIGN_FOLDED:
				is_v_sign = True

		# --- MENU SYSTEM ---
		if MENU_OPEN:
			cv2.putText(img, "MENU ACTIVE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

			for btn in menu_buttons:
				hovering = btn.is_hovered(cursor_x, cursor_y)
				btn.draw(img, hovering)

				if hovering and is_pinch:
					current_time = time.time()
					if current_time - last_click_time > CLICK_COOLDOWN:
						last_click_time = current_time
						print(f"Clicked: {btn.text}")

						if btn.text == "EXIT":
							MENU_OPEN = False
						else:
							cv2.putText(
								img,
								f"SELECTED: {btn.text}",
								(300, 50),
								cv2.FONT_HERSHEY_SIMPLEX,
								1,
								(0, 0, 255),
								2,
							)

		else:
			cv2.putText(
				img,
				"Show V-SIGN (Right Hand) to Open Menu",
				(50, 450),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.7,
				(200, 200, 200),
				2,
			)

			if is_v_sign:
				MENU_OPEN = True
				print("Menu Opened!")
				time.sleep(0.5)

		if DEBUG_OVERLAY:
			cv2.putText(
				img,
				f"idx:{d_index:.1f} mid:{d_middle:.1f} ring:{d_ring:.1f} pink:{d_pinky:.1f}",
				(10, CAM_HEIGHT - 20),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.6,
				(255, 255, 255),
				1,
			)

		cv2.imshow("Menu System", img)
		if cv2.waitKey(1) & 0xFF == ord("q"):
			break

	cap.release()
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()
