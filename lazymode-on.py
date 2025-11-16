import cv2
import mediapipe as mp
import pyautogui
import numpy as np
from collections import deque

# Disable PyAutoGUI failsafe
pyautogui.FAILSAFE = False

# Initialize MediaPipe
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Screen dimensions
screen_w, screen_h = pyautogui.size()

# Smoothing for cursor movement
smoothing = 7
cursor_positions = deque(maxlen=smoothing)

# Click detection thresholds
PINCH_THRESHOLD = 0.04  # Distance threshold for pinch detection
click_cooldown = 0
COOLDOWN_FRAMES = 15

# Scroll state
scroll_hand_y_prev = None
SCROLL_SENSITIVITY = 3

def get_distance(p1, p2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def detect_pinch(hand_landmarks, handedness):
    """Detect thumb-index finger pinch for clicking"""
    # Thumb tip and index finger tip landmarks
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    
    distance = get_distance(
        (thumb_tip.x, thumb_tip.y),
        (index_tip.x, index_tip.y)
    )
    
    return distance < PINCH_THRESHOLD, handedness

def smooth_cursor(x, y):
    """Apply smoothing to cursor movement"""
    cursor_positions.append((x, y))
    if len(cursor_positions) == smoothing:
        avg_x = sum([pos[0] for pos in cursor_positions]) / smoothing
        avg_y = sum([pos[1] for pos in cursor_positions]) / smoothing
        return int(avg_x), int(avg_y)
    return x, y

# Initialize webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Initialize MediaPipe solutions
with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh, mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:
    
    print("Starting eye and hand tracking...")
    print("Controls:")
    print("- Move cursor with your eyes (look at screen)")
    print("- Right hand: Pinch thumb + index to RIGHT CLICK")
    print("- Left hand: Pinch thumb + index to LEFT CLICK")
    print("- Hold both hands flat and move vertically to SCROLL")
    print("- Press 'q' to quit")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue
        
        # Flip frame horizontally for mirror view
        frame = cv2.flip(frame, 1)
        frame_h, frame_w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process face mesh for eye tracking
        face_results = face_mesh.process(rgb_frame)
        
        # Process hands
        hand_results = hands.process(rgb_frame)
        
        # Eye tracking for cursor control
        if face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0]
            
            # Use iris center (landmark 468-473 for left iris, 473-478 for right iris)
            # We'll use the average of both eyes
            left_iris = face_landmarks.landmark[468]  # Left iris center
            right_iris = face_landmarks.landmark[473]  # Right iris center
            
            # Average eye position
            avg_x = (left_iris.x + right_iris.x) / 2
            avg_y = (left_iris.y + right_iris.y) / 2
            
            # Map to screen coordinates with some adjustment
            # Adding offset to make it more natural
            screen_x = int(avg_x * screen_w * 1.5 - screen_w * 0.25)
            screen_y = int(avg_y * screen_h * 1.5 - screen_h * 0.25)
            
            # Clamp to screen boundaries
            screen_x = max(0, min(screen_w - 1, screen_x))
            screen_y = max(0, min(screen_h - 1, screen_y))
            
            # Apply smoothing and move cursor
            smooth_x, smooth_y = smooth_cursor(screen_x, screen_y)
            pyautogui.moveTo(smooth_x, smooth_y, duration=0)
            
            # Visual feedback
            cv2.circle(frame, (int(avg_x * frame_w), int(avg_y * frame_h)), 5, (0, 255, 0), -1)
        
        # Hand tracking for clicks and scroll
        if hand_results.multi_hand_landmarks:
            left_hand_detected = False
            right_hand_detected = False
            
            for hand_landmarks, handedness in zip(hand_results.multi_hand_landmarks, hand_results.multi_handedness):
                # Draw hand landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )
                
                hand_label = handedness.classification[0].label
                
                # Detect pinch gestures for clicking
                is_pinching, hand_type = detect_pinch(hand_landmarks, hand_label)
                
                if is_pinching and click_cooldown == 0:
                    if hand_type == "Right":
                        pyautogui.click(button='right')
                        click_cooldown = COOLDOWN_FRAMES
                        cv2.putText(frame, "RIGHT CLICK", (10, 60), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    elif hand_type == "Left":
                        pyautogui.click(button='left')
                        click_cooldown = COOLDOWN_FRAMES
                        cv2.putText(frame, "LEFT CLICK", (10, 60), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                
                # Track hand position for scrolling
                wrist = hand_landmarks.landmark[0]
                hand_y = wrist.y * frame_h
                
                if hand_label == "Right":
                    right_hand_detected = True
                    right_hand_y = hand_y
                elif hand_label == "Left":
                    left_hand_detected = True
                    left_hand_y = hand_y
            
            # Scroll when both hands are detected
            if left_hand_detected and right_hand_detected:
                avg_hand_y = (right_hand_y + left_hand_y) / 2
                
                if scroll_hand_y_prev is not None:
                    delta_y = scroll_hand_y_prev - avg_hand_y
                    if abs(delta_y) > 10:  # Threshold to avoid jitter
                        scroll_amount = int(delta_y / SCROLL_SENSITIVITY)
                        pyautogui.scroll(scroll_amount)
                        cv2.putText(frame, f"SCROLL: {scroll_amount}", (10, 90), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                scroll_hand_y_prev = avg_hand_y
            else:
                scroll_hand_y_prev = None
        
        # Decrease click cooldown
        if click_cooldown > 0:
            click_cooldown -= 1
        
        # Display info
        cv2.putText(frame, "Eye & Hand Control Active", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Eye & Hand Tracking', frame)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
