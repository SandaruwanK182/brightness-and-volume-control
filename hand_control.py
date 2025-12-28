import cv2
import mediapipe as mp
import math
import numpy as np
import warnings
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import screen_brightness_control as sbc

# --- SILENCE WARNINGS ---
# This hides the confusing "SymbolDatabase" warning you saw
warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
CAMERA_ID = 0
CONFIDENCE_THRESHOLD = 0.7

# --- INITIALIZATION ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=CONFIDENCE_THRESHOLD,
    min_tracking_confidence=CONFIDENCE_THRESHOLD
)
mp_draw = mp.solutions.drawing_utils

# --- AUDIO CONTROL SETUP ---
# We use a try-except block to handle different versions of pycaw
try:
    devices = AudioUtilities.GetSpeakers()
    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    volume = cast(interface, POINTER(IAudioEndpointVolume))
except:
    # Fallback for newer versions or different setups
    devices = AudioUtilities.GetSpeakers()
    interface = devices.EndpointVolume
    volume = cast(interface, POINTER(IAudioEndpointVolume))

vol_range = volume.GetVolumeRange()
min_vol = vol_range[0]
max_vol = vol_range[1]

# --- HELPER FUNCTIONS ---
def map_range(value, in_min, in_max, out_min, out_max):
    return np.interp(value, [in_min, in_max], [out_min, out_max])

# --- MAIN LOOP ---
cap = cv2.VideoCapture(CAMERA_ID)

print("----------------------------------------------------------------")
print(" SYSTEM READY ")
print(" Left Hand  = Brightness")
print(" Right Hand = Volume")
print(" Press 'q' to exit")
print("----------------------------------------------------------------")

while True:
    success, img = cap.read()
    if not success:
        print("Failed to capture image. Check camera.")
        break

    # Flip image for mirror effect
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Process Hands
    results = hands.process(img_rgb)
    
    # If hands are detected
    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            
            # 1. Get Hand Label (Left or Right)
            hand_label = handedness.classification[0].label 
            
            # 2. Draw Landmarks
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # 3. Get Coordinates (Crucial Step: Must be inside the loop)
            h, w, c = img.shape
            x_thumb = int(hand_landmarks.landmark[4].x * w)
            y_thumb = int(hand_landmarks.landmark[4].y * h)
            x_index = int(hand_landmarks.landmark[8].x * w)
            y_index = int(hand_landmarks.landmark[8].y * h)
            
            # 4. Calculate Distance
            distance = math.hypot(x_index - x_thumb, y_index - y_thumb)
            
            # 5. Visuals (Line between fingers)
            cv2.line(img, (x_thumb, y_thumb), (x_index, y_index), (255, 0, 255), 3)
            cv2.circle(img, (x_thumb, y_thumb), 10, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x_index, y_index), 10, (255, 0, 255), cv2.FILLED)
            
            # 6. RIGHT HAND -> VOLUME CONTROL
            if hand_label == "Right":
                vol_level = map_range(distance, 20, 200, min_vol, max_vol)
                volume.SetMasterVolumeLevel(vol_level, None)
                
                # Volume Bar Visual
                vol_bar = map_range(distance, 20, 200, 400, 150)
                vol_per = map_range(distance, 20, 200, 0, 100)
                
                cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3)
                cv2.rectangle(img, (50, int(vol_bar)), (85, 400), (0, 255, 0), cv2.FILLED)
                cv2.putText(img, f'Vol: {int(vol_per)}%', (40, 450), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
            
            # 7. LEFT HAND -> BRIGHTNESS CONTROL
            elif hand_label == "Left":
                brightness_level = map_range(distance, 20, 200, 0, 100)
                try:
                    sbc.set_brightness(int(brightness_level))
                except:
                    pass # Ignore errors if brightness can't be set quickly enough

                # Brightness Bar Visual
                bright_bar = map_range(distance, 20, 200, 400, 150)
                bright_per = map_range(distance, 20, 200, 0, 100)
                
                cv2.rectangle(img, (w-85, 150), (w-50, 400), (0, 255, 255), 3)
                cv2.rectangle(img, (w-85, int(bright_bar)), (w-50, 400), (0, 255, 255), cv2.FILLED)
                cv2.putText(img, f'Brt: {int(bright_per)}%', (w-100, 450), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 255), 2)

    # Show the window
    cv2.imshow("Hand Gesture Control", img)
    
    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()