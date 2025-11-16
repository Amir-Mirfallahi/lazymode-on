import cv2
import mediapipe as mp
import pyautogui
import numpy as np
from collections import deque

# Disable PyAutoGUI failsafe
pyautogui.FAILSAFE = False

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Screen dimensions
screen_w, screen_h = pyautogui.size()

# Smoothing for cursor movement
smoothing = 5
cursor_positions = deque(maxlen=smoothing)

# Click detection thresholds
PINCH_THRESHOLD = 0.04  # Distance threshold for pinch detection
click_cooldown = 0
COOLDOWN_FRAMES = 15

# Scroll state
scroll_hand_y_prev = None
SCROLL_SENSITIVITY = 15  # Increased from 3 for faster scrolling
SCROLL_THRESHOLD = 5     # Reduced threshold for more responsive scrolling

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

# Initialize MediaPipe Hands
with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:
    
    print("Starting hand tracking...")
    print("Controls:")
    print("- Move cursor with your INDEX FINGER (right hand)")
    print("- Right hand: Pinch thumb + index to RIGHT CLICK")
    print("- Left hand: Pinch thumb + index to LEFT CLICK")
    print("- Hold both hands flat and move vertically to SCROLL (faster now)")
    print("- Press 'q' to quit")
    
    cursor_hand = None  # Track which hand is controlling cursor
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue
        
        # Flip frame horizontally for mirror view
        frame = cv2.flip(frame, 1)
        frame_h, frame_w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process hands
        hand_results = hands.process(rgb_frame)
        
        # Hand tracking
        if hand_results.multi_hand_landmarks:
            left_hand_data = None
            right_hand_data = None
            
            for hand_landmarks, handedness in zip(hand_results.multi_hand_landmarks, hand_results.multi_handedness):
                # Draw hand landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )
                
                hand_label = handedness.classification[0].label
                
                # Store hand data
                if hand_label == "Right":
                    right_hand_data = hand_landmarks
                elif hand_label == "Left":
                    left_hand_data = hand_landmarks
            
            # Cursor control with right hand index finger
            if right_hand_data:
                index_tip = right_hand_data.landmark[8]  # Index finger tip
                
                # Map finger position to screen coordinates
                # Invert and scale for more natural control
                screen_x = int(index_tip.x * screen_w)
                screen_y = int(index_tip.y * screen_h)
                
                # Clamp to screen boundaries
                screen_x = max(0, min(screen_w - 1, screen_x))
                screen_y = max(0, min(screen_h - 1, screen_y))
                
                # Apply smoothing and move cursor
                smooth_x, smooth_y = smooth_cursor(screen_x, screen_y)
                pyautogui.moveTo(smooth_x, smooth_y, duration=0)
                
                # Visual feedback for cursor control
                cv2.circle(frame, (int(index_tip.x * frame_w), int(index_tip.y * frame_h)), 
                          10, (0, 255, 0), -1)
                cv2.putText(frame, "CURSOR", (int(index_tip.x * frame_w) + 15, 
                           int(index_tip.y * frame_h)), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Click detection for both hands
            if right_hand_data:
                is_pinching, _ = detect_pinch(right_hand_data, "Right")
                if is_pinching and click_cooldown == 0:
                    pyautogui.click(button='right')
                    click_cooldown = COOLDOWN_FRAMES
                    cv2.putText(frame, "RIGHT CLICK", (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            if left_hand_data:
                is_pinching, _ = detect_pinch(left_hand_data, "Left")
                if is_pinching and click_cooldown == 0:
                    pyautogui.click(button='left')
                    click_cooldown = COOLDOWN_FRAMES
                    cv2.putText(frame, "LEFT CLICK", (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            
            # Scroll when both hands are detected
            if left_hand_data and right_hand_data:
                # Use wrist position for scrolling
                left_wrist = left_hand_data.landmark[0]
                right_wrist = right_hand_data.landmark[0]
                
                left_hand_y = left_wrist.y * frame_h
                right_hand_y = right_wrist.y * frame_h
                avg_hand_y = (right_hand_y + left_hand_y) / 2
                
                if scroll_hand_y_prev is not None:
                    delta_y = scroll_hand_y_prev - avg_hand_y
                    if abs(delta_y) > SCROLL_THRESHOLD:
                        # Increased scroll amount for faster scrolling
                        scroll_amount = int(delta_y / SCROLL_SENSITIVITY)
                        # Apply exponential scaling for even faster scrolling with larger movements
                        if abs(scroll_amount) > 1:
                            scroll_amount = int(scroll_amount * 1.5)
                        pyautogui.scroll(scroll_amount)
                        
                        cv2.putText(frame, f"SCROLL: {scroll_amount}", (10, 90), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                scroll_hand_y_prev = avg_hand_y
            else:
                scroll_hand_y_prev = None
        else:
            scroll_hand_y_prev = None
        
        # Decrease click cooldown
        if click_cooldown > 0:
            click_cooldown -= 1
        
        # Display info
        cv2.putText(frame, "Hand Control Active - Index Finger Moves Cursor", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow('Hand Tracking Control', frame)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
