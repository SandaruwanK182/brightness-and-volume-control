
import mediapipe as mp
import math
import numpy as np
import warnings
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
import screen_brightness_control as sbc
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QFrame, QStyle
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import (
    QImage, QPixmap, QFont, QColor, QPainter, QPen, QBrush,
    QLinearGradient, QIcon
)
from PyQt5.QtWidgets import QProgressBar
import sys

# --- SILENCE WARNINGS ---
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
try:
    devices = AudioUtilities.GetSpeakers()
    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    volume = cast(interface, POINTER(IAudioEndpointVolume))
except:
    devices = AudioUtilities.GetSpeakers()
    interface = devices.EndpointVolume
    volume = cast(interface, POINTER(IAudioEndpointVolume))

vol_range = volume.GetVolumeRange()
min_vol = vol_range[0]
max_vol = vol_range[1]

# --- HELPER FUNCTIONS ---
def map_range(value, in_min, in_max, out_min, out_max):
    return np.interp(value, [in_min, in_max], [out_min, out_max])

class HandGestureWorker(QThread):
    """Worker thread for hand gesture detection"""
    frame_signal = pyqtSignal(np.ndarray)
    volume_signal = pyqtSignal(int)
    brightness_signal = pyqtSignal(int)
    status_signal = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        self.cap = cv2.VideoCapture(CAMERA_ID)
        self.is_running = True
        
    def run(self):
        while self.is_running:
            success, img = self.cap.read()
            if not success:
                self.status_signal.emit("Camera Error")
                break
            
            img = cv2.flip(img, 1)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            
            if results.multi_hand_landmarks:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    hand_label = handedness.classification[0].label
                    
                    mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    h, w, c = img.shape
                    x_thumb = int(hand_landmarks.landmark[4].x * w)
                    y_thumb = int(hand_landmarks.landmark[4].y * h)
                    x_index = int(hand_landmarks.landmark[8].x * w)
                    y_index = int(hand_landmarks.landmark[8].y * h)
                    
                    distance = math.hypot(x_index - x_thumb, y_index - y_thumb)
                    
                    cv2.line(img, (x_thumb, y_thumb), (x_index, y_index), (0, 255, 255), 3)
                    cv2.circle(img, (x_thumb, y_thumb), 10, (0, 255, 255), cv2.FILLED)
                    cv2.circle(img, (x_index, y_index), 10, (0, 255, 255), cv2.FILLED)
                    
                    if hand_label == "Right":
                        vol_level = map_range(distance, 20, 200, min_vol, max_vol)
                        volume.SetMasterVolumeLevel(vol_level, None)
                        vol_per = int(map_range(distance, 20, 200, 0, 100))
                        self.volume_signal.emit(vol_per)
                    
                    elif hand_label == "Left":
                        brightness_level = int(map_range(distance, 20, 200, 0, 100))
                        try:
                            sbc.set_brightness(brightness_level)
                        except:
                            pass
                        self.brightness_signal.emit(brightness_level)
            
            # Add UI overlay to frame
            h, w, c = img.shape
            overlay = img.copy()
            cv2.rectangle(overlay, (10, 10), (w-10, 50), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
            cv2.putText(img, "Left Hand: Brightness | Right Hand: Volume", 
                       (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            self.frame_signal.emit(img)
    
    def stop(self):
        self.is_running = False
        self.cap.release()

class ModernVolumeBar(QProgressBar):
    """Custom modern progress bar for volume"""
    def __init__(self):
        super().__init__()
        self.setStyleSheet("""
            QProgressBar {
                border: 2px solid #2E3440;
                border-radius: 8px;
                background-color: #1A1A1A;
                height: 20px;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #00D4FF, stop:1 #0099FF);
                border-radius: 6px;
            }
        """)

class ModernBrightnessBar(QProgressBar):
    """Custom modern progress bar for brightness"""
    def __init__(self):
        super().__init__()
        self.setStyleSheet("""
            QProgressBar {
                border: 2px solid #2E3440;
                border-radius: 8px;
                background-color: #1A1A1A;
                height: 20px;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #FFD700, stop:1 #FF9500);
                border-radius: 6px;
            }
        """)

class HandControlUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.worker = HandGestureWorker()
        self.worker.frame_signal.connect(self.update_frame)
        self.worker.volume_signal.connect(self.update_volume)
        self.worker.brightness_signal.connect(self.update_brightness)
        self.worker.status_signal.connect(self.update_status)
        
        self.init_ui()
        self.worker.start()
    
    def init_ui(self):
        """Initialize the UI"""
        self.setWindowTitle("Hand Gesture Control System")
        self.setGeometry(100, 100, 1400, 800)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #0F0F0F;
            }
        """)
        
        # Main Widget
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(20, 20, 20, 20)
        
        # --- LEFT SIDE: Camera Feed ---
        left_panel = QFrame()
        left_panel.setStyleSheet("""
            QFrame {
                background-color: #1A1A1A;
                border: 2px solid #2E3440;
                border-radius: 12px;
            }
        """)
        left_layout = QVBoxLayout(left_panel)
        
        # Camera Label
        self.camera_label = QLabel()
        self.camera_label.setMinimumSize(700, 600)
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setStyleSheet("background-color: #000000; border-radius: 8px;")
        left_layout.addWidget(self.camera_label)
        
        main_layout.addWidget(left_panel, 2)
        
        # --- RIGHT SIDE: Controls ---
        right_panel = QFrame()
        right_panel.setStyleSheet("""
            QFrame {
                background-color: #1A1A1A;
                border: 2px solid #2E3440;
                border-radius: 12px;
            }
        """)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(30)
        right_layout.setContentsMargins(30, 30, 30, 30)
        
        # --- VOLUME CONTROL ---
        volume_title = QLabel("🔊 VOLUME")
        volume_title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        volume_title.setStyleSheet("color: #00D4FF;")
        right_layout.addWidget(volume_title)
        
        self.volume_value = QLabel("0%")
        self.volume_value.setFont(QFont("Segoe UI", 36, QFont.Bold))
        self.volume_value.setStyleSheet("color: #00D4FF; text-align: center;")
        self.volume_value.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.volume_value)
        
        self.volume_bar = ModernVolumeBar()
        self.volume_bar.setRange(0, 100)
        self.volume_bar.setValue(0)
        right_layout.addWidget(self.volume_bar)
        
        # Add spacing
        right_layout.addSpacing(30)
        
        # --- BRIGHTNESS CONTROL ---
        brightness_title = QLabel("☀️ BRIGHTNESS")
        brightness_title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        brightness_title.setStyleSheet("color: #FFD700;")
        right_layout.addWidget(brightness_title)
        
        self.brightness_value = QLabel("0%")
        self.brightness_value.setFont(QFont("Segoe UI", 36, QFont.Bold))
        self.brightness_value.setStyleSheet("color: #FFD700; text-align: center;")
        self.brightness_value.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.brightness_value)
        
        self.brightness_bar = ModernBrightnessBar()
        self.brightness_bar.setRange(0, 100)
        self.brightness_bar.setValue(0)
        right_layout.addWidget(self.brightness_bar)
        
        # Add spacing
        right_layout.addSpacing(40)
        
        # --- STATUS SECTION ---
        status_title = QLabel("STATUS")
        status_title.setFont(QFont("Segoe UI", 12, QFont.Bold))
        status_title.setStyleSheet("color: #A0A0A0;")
        right_layout.addWidget(status_title)
        
        self.status_label = QLabel("System Ready")
        self.status_label.setFont(QFont("Segoe UI", 11))
        self.status_label.setStyleSheet("color: #00FF00; padding: 10px;")
        self.status_label.setWordWrap(True)
        right_layout.addWidget(self.status_label)
        
        # Add stretch
        right_layout.addStretch()
        
        main_layout.addWidget(right_panel, 1)
        
        # Set window icon
        self.setWindowIcon(self.style().standardIcon(QStyle.SP_ComputerIcon))
    
    def update_frame(self, frame):
        """Update the camera frame display"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaledToWidth(700, Qt.SmoothTransformation)
        self.camera_label.setPixmap(scaled_pixmap)
    
    def update_volume(self, value):
        """Update volume display"""
        self.volume_value.setText(f"{value}%")
        self.volume_bar.setValue(value)
    
    def update_brightness(self, value):
        """Update brightness display"""
        self.brightness_value.setText(f"{value}%")
        self.brightness_bar.setValue(value)
    
    def update_status(self, status):
        """Update status message"""
        self.status_label.setText(f"⚠️ {status}")
    
    def closeEvent(self, event):
        """Clean up when closing"""
        self.worker.stop()
        self.worker.wait()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = HandControlUI()
    window.show()
    sys.exit(app.exec_())
