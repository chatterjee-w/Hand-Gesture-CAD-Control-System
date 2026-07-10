import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os

# --- 1. SETUP & CONFIGURATION ---
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, 'hand_landmarker.task')
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

# Output file for OpenSCAD
SCAD_FILE = "design_output.scad"

# State Variables
trajectory = []  # Stores the path of the right index finger
is_drawing = False
left_hand_in_frame = False  # Track if left hand is currently detected
was_left_hand_in_frame = False  # Track if left hand was in previous frame
was_left_hand_active = False  # Track if left hand was active in previous frame
right_hand_in_frame = False  # Track if right hand is currently detected
was_right_hand_in_frame = False  # Track if right hand was in previous frame
was_both_hands_in_frame = False  # Track if both hands were in frame previously
shapes_list = []  # Stores all shapes with their z-positions
current_z_position = 0  # Tracks the cumulative z-position for stacking
previous_trajectories = []  # Stores all completed trajectories for visualization

# --- 2. HELPER FUNCTIONS ---

def draw_hand_skeleton(frame, hand_landmarks):
    HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16), (17, 18), (18, 19), (19, 20), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]
    h, w, _ = frame.shape
    for lm in hand_landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), cv2.FILLED)
    for connection in HAND_CONNECTIONS:
        start_idx = connection[0]
        end_idx = connection[1]
        x1, y1 = int(hand_landmarks[start_idx].x * w), int(hand_landmarks[start_idx].y * h)
        x2, y2 = int(hand_landmarks[end_idx].x * w), int(hand_landmarks[end_idx].y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

def is_left_hand_open(hand_lms):
    tips = [8, 12, 16, 20]
    for tip in tips:
        if hand_lms[tip].y > hand_lms[tip - 2].y:
            return False
    return True

def is_left_hand_closed(hand_lms):
    tips = [8, 12, 16, 20]
    for tip in tips:
        if hand_lms[tip].y < hand_lms[tip - 2].y:
            return False
    return True

def is_right_hand_closed(hand_lms):
    tips = [8, 12, 16, 20]
    for tip in tips:
        if hand_lms[tip].y < hand_lms[tip - 2].y:
            return False
    return True

def calculate_hand_rotation(hand_lms):
    wrist = hand_lms[0]
    middle_mcp = hand_lms[9]
    dx = middle_mcp.x - wrist.x
    dy = middle_mcp.y - wrist.y
    angle_rad = np.arctan2(dy, dx)
    angle_deg = np.degrees(angle_rad)
    return int(abs(angle_deg))

def recognize_shape(points):
    if len(points) < 20: 
        print("Drawing too short, ignored.")
        return None

    contour = np.array(points).astype(np.int32)
    x, y, w, h = cv2.boundingRect(contour)
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    corners = len(approx)

    scale = 0.2 
    scad_w = int(w * scale)
    scad_h = int(h * scale)
    scad_depth = 20

    print(f"Detected: {corners} corners. Size: {scad_w}x{scad_h}")

    if corners == 3:
        radius = (scad_w + scad_h) / 4
        shape_type = "cylinder"
        shape_params = {"r": radius, "h": scad_depth, "fn": 3}
    elif corners == 4:
        shape_type = "cube"
        shape_params = {"w": scad_w, "h": scad_h, "d": scad_depth}
    else:
        radius = (scad_w + scad_h) / 4
        shape_type = "cylinder"
        shape_params = {"r": radius, "h": scad_depth}
    
    return {
        "type": shape_type,
        "params": shape_params,
        "depth": scad_depth
    }

def generate_scad_with_shape(shape_info):
    shape_type = shape_info["type"]
    params = shape_info["params"]
    
    if shape_type == "cylinder":
        r = params["r"]
        h = params["h"]
        fn = params.get("fn", 0)
        if fn > 0:
            base = f"cylinder(r={r}, h={h}, $fn={fn}, center=true);"
        else:
            base = f"cylinder(r={r}, h={h}, center=true);"
    elif shape_type == "cube":
        w = params["w"]
        h = params["h"]
        d = params["d"]
        base = f"cube([{w}, {h}, {d}], center=true);"

    rotation = shape_info.get("rotation", None)
    if rotation is not None:
        return f"rotate([0,{rotation},0]) {base}"
    return base

def build_combined_scad():
    if not shapes_list:
        return None
    scad_lines = []
    z_pos = 0
    for shape_info in shapes_list:
        shape_code = generate_scad_with_shape(shape_info)
        translated = f"translate([0, 0, {z_pos}]) {shape_code}"
        scad_lines.append(translated)
        z_pos += shape_info["depth"]
    return "\n".join(scad_lines)

def update_scad_file_combined():
    combined_code = build_combined_scad()
    if combined_code:
        with open(SCAD_FILE, "w") as f:
            f.write(combined_code)
        print(f"Updated SCAD with {len(shapes_list)} stacked shapes")
        print(f"Total height: {sum(s['depth'] for s in shapes_list)} units")

# --- 3. MAIN LOOP ---
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(mp_image)
    
    left_hand_active = False
    left_hand_in_frame = False
    left_hand_closed = False
    right_hand_in_frame = False
    right_hand_closed = False
    right_hand_rotation = 0
    
    if detection_result.hand_landmarks:
        for idx, hand_lms in enumerate(detection_result.hand_landmarks):
            label = detection_result.handedness[idx][0].category_name
            
            draw_hand_skeleton(frame, hand_lms)
            
            if label == 'Left':
                left_hand_in_frame = True
                if is_left_hand_open(hand_lms):
                    left_hand_active = True
                    left_hand_closed = False
                    cv2.putText(frame, "MODE: DRAW", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                elif is_left_hand_closed(hand_lms):
                    left_hand_active = False
                    left_hand_closed = True
                    cv2.putText(frame, "MODE: PAUSE", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 165, 0), 2)
            
            if label == 'Right':
                right_hand_in_frame = True
                if left_hand_active:
                    is_drawing = True
                    x = int(hand_lms[8].x * w)
                    y = int(hand_lms[8].y * h)
                    trajectory.append([x, y])
                
                if is_right_hand_closed(hand_lms):
                    right_hand_closed = True
                    right_hand_rotation = calculate_hand_rotation(hand_lms)

            if label == 'Right' and trajectory:
                pts = np.array(trajectory, np.int32)
                cv2.polylines(frame, [pts], False, (255, 0, 0), 2)
    
    if left_hand_closed and right_hand_closed:
        rotation_clamped = max(0, min(180, right_hand_rotation))
        cv2.putText(frame, f"Rotation: {rotation_clamped:.1f}deg", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)

    for prev_traj in previous_trajectories:
        if prev_traj:
            pts = np.array(prev_traj, np.int32)
            cv2.polylines(frame, [pts], False, (0, 255, 255), 2)

    if was_both_hands_in_frame and not left_hand_in_frame and not right_hand_in_frame:
        previous_trajectories = []
        trajectory = []
        is_drawing = False
        print("Both hands left frame. Drawing cleared.")
    
    if was_left_hand_in_frame and not left_hand_in_frame and trajectory:
        shape_info = recognize_shape(trajectory)
        if shape_info:
            previous_trajectories.append(trajectory.copy())
            shape_info["rotation"] = right_hand_rotation
            shapes_list.append(shape_info)
            update_scad_file_combined()
            current_z_position += shape_info["depth"]
        
        trajectory = []
        is_drawing = False
        print(f"Left hand left frame. Shape #{len(shapes_list)} saved.")
    
    if not was_left_hand_active and left_hand_active:
        trajectory = []
        print("Drawing resumed from current finger position.")
    
    was_left_hand_in_frame = left_hand_in_frame
    was_left_hand_active = left_hand_active
    was_right_hand_in_frame = right_hand_in_frame
    was_both_hands_in_frame = left_hand_in_frame and right_hand_in_frame

    display_frame = cv2.resize(frame, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    cv2.imshow("HG3D Prototype", display_frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif was_right_hand_in_frame==False:
        shapes_list = []
        previous_trajectories = []
        current_z_position = 0
        trajectory = []
        with open(SCAD_FILE, "w") as f:
            f.write("")

cap.release()
cv2.destroyAllWindows()
