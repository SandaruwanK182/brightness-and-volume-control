
import cv2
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
    QLabel, QSlider, QFrame, QStyle, QGraphicsDropShadowEffect,
    QProgressBar, QPushButton, QSizePolicy
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QPropertyAnimation, QEasingCurve, QSize
from PyQt5.QtGui import (
    QImage, QPixmap, QFont, QColor, QPainter, QPen, QBrush,
    QLinearGradient, QIcon, QPalette, QFontDatabase
)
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
    """Custom modern progress bar for volume with glow effect"""
    def __init__(self):
        super().__init__()
        self.setTextVisible(False)
        self.setFixedHeight(12)
        self.setStyleSheet("""
            QProgressBar {
                border: none;
                border-radius: 6px;
                background-color: rgba(0, 212, 255, 0.1);
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #00D4FF, stop:0.5 #00B4FF, stop:1 #0099FF);
                border-radius: 6px;
            }
        """)
        
        # Add glow effect
        glow = QGraphicsDropShadowEffect()
        glow.setBlurRadius(20)
        glow.setColor(QColor(0, 212, 255, 100))
        glow.setOffset(0, 0)
        self.setGraphicsEffect(glow)


class ModernBrightnessBar(QProgressBar):
    """Custom modern progress bar for brightness with glow effect"""
    def __init__(self):
        super().__init__()
        self.setTextVisible(False)
        self.setFixedHeight(12)
        self.setStyleSheet("""
            QProgressBar {
                border: none;
                border-radius: 6px;
                background-color: rgba(255, 215, 0, 0.1);
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #FFD700, stop:0.5 #FFAA00, stop:1 #FF9500);
                border-radius: 6px;
            }
        """)
        
        # Add glow effect
        glow = QGraphicsDropShadowEffect()
        glow.setBlurRadius(20)
        glow.setColor(QColor(255, 215, 0, 100))
        glow.setOffset(0, 0)
        self.setGraphicsEffect(glow)


class GlassCard(QFrame):
    """Modern glass-morphism card widget"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("""
            QFrame {
                background-color: rgba(30, 30, 40, 0.85);
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 20px;
            }
        """)
        
        # Add shadow effect
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(30)
        shadow.setColor(QColor(0, 0, 0, 80))
        shadow.setOffset(0, 10)
        self.setGraphicsEffect(shadow)


class StatusIndicator(QWidget):
    """Animated status indicator dot"""
    def __init__(self, color="#00FF00", parent=None):
        super().__init__(parent)
        self.color = color
        self.setFixedSize(12, 12)
        self._opacity = 1.0
        
        # Pulse animation timer
        self.timer = QTimer()
        self.timer.timeout.connect(self._pulse)
        self.timer.start(50)
        self._direction = -1
    
    def _pulse(self):
        self._opacity += 0.05 * self._direction
        if self._opacity <= 0.3:
            self._direction = 1
        elif self._opacity >= 1.0:
            self._direction = -1
        self.update()
    
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Draw glow
        gradient = QLinearGradient(0, 0, self.width(), self.height())
        color = QColor(self.color)
        color.setAlphaF(self._opacity * 0.3)
        painter.setBrush(QBrush(color))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(0, 0, 12, 12)
        
        # Draw core
        color.setAlphaF(self._opacity)
        painter.setBrush(QBrush(color))
        painter.drawEllipse(3, 3, 6, 6)


class HandIndicator(QFrame):
    """Visual indicator for hand detection"""
    def __init__(self, hand_type="left", parent=None):
        super().__init__(parent)
        self.hand_type = hand_type
        self.is_active = False
        self.setFixedSize(80, 100)
        self._update_style()
    
    def _update_style(self):
        color = "#FFD700" if self.hand_type == "left" else "#00D4FF"
        opacity = "1.0" if self.is_active else "0.3"
        self.setStyleSheet(f"""
            QFrame {{
                background-color: rgba({self._hex_to_rgb(color)}, {opacity});
                border: 2px solid {color};
                border-radius: 15px;
            }}
        """)
    
    def _hex_to_rgb(self, hex_color):
        hex_color = hex_color.lstrip('#')
        r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        return f"{r}, {g}, {b}"
    
    def set_active(self, active):
        self.is_active = active
        self._update_style()

class HandControlUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.worker = HandGestureWorker()
        self.worker.frame_signal.connect(self.update_frame)
        self.worker.volume_signal.connect(self.update_volume)
        self.worker.brightness_signal.connect(self.update_brightness)
        self.worker.status_signal.connect(self.update_status)
        
        self.current_volume = 0
        self.current_brightness = 0
        
        self.init_ui()
        self.worker.start()
    
    def init_ui(self):
        """Initialize the modern UI"""
        self.setWindowTitle("✋ Hand Gesture Control")
        self.setGeometry(50, 50, 1500, 900)
        
        # Main Widget with gradient background
        main_widget = QWidget()
        main_widget.setStyleSheet("""
            QWidget {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #0a0a0f, stop:0.5 #12121a, stop:1 #0a0a0f);
            }
        """)
        self.setCentralWidget(main_widget)
        
        # Main Layout
        main_layout = QVBoxLayout(main_widget)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(30, 30, 30, 30)
        
        # --- HEADER ---
        header = self._create_header()
        main_layout.addWidget(header)
        
        # --- CONTENT AREA ---
        content_layout = QHBoxLayout()
        content_layout.setSpacing(25)
        
        # Left Panel - Camera
        camera_card = self._create_camera_panel()
        content_layout.addWidget(camera_card, 3)
        
        # Right Panel - Controls
        controls_card = self._create_controls_panel()
        content_layout.addWidget(controls_card, 2)
        
        main_layout.addLayout(content_layout)
        
        # --- FOOTER ---
        footer = self._create_footer()
        main_layout.addWidget(footer)
    
    def _create_header(self):
        """Create the header section"""
        header = QFrame()
        header.setFixedHeight(80)
        header.setStyleSheet("""
            QFrame {
                background: transparent;
            }
        """)
        
        layout = QHBoxLayout(header)
        layout.setContentsMargins(10, 0, 10, 0)
        
        # Logo and Title
        title_layout = QHBoxLayout()
        
        logo_label = QLabel("✋")
        logo_label.setFont(QFont("Segoe UI Emoji", 32))
        logo_label.setStyleSheet("color: #00D4FF;")
        title_layout.addWidget(logo_label)
        
        title = QLabel("Hand Gesture Control")
        title.setFont(QFont("Segoe UI", 28, QFont.Bold))
        title.setStyleSheet("""
            color: white;
            padding-left: 10px;
        """)
        title_layout.addWidget(title)
        
        subtitle = QLabel("Control your PC with gestures")
        subtitle.setFont(QFont("Segoe UI", 11))
        subtitle.setStyleSheet("color: rgba(255, 255, 255, 0.5); padding-left: 20px;")
        title_layout.addWidget(subtitle)
        
        title_layout.addStretch()
        layout.addLayout(title_layout)
        
        # Status indicator
        status_layout = QHBoxLayout()
        self.status_dot = StatusIndicator("#00FF00")
        status_layout.addWidget(self.status_dot)
        
        self.header_status = QLabel("System Active")
        self.header_status.setFont(QFont("Segoe UI", 10))
        self.header_status.setStyleSheet("color: #00FF00; padding-left: 8px;")
        status_layout.addWidget(self.header_status)
        
        layout.addLayout(status_layout)
        
        return header
    
    def _create_camera_panel(self):
        """Create the camera display panel"""
        card = GlassCard()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)
        
        # Camera header
        cam_header = QHBoxLayout()
        cam_title = QLabel("📷 Live Camera Feed")
        cam_title.setFont(QFont("Segoe UI", 14, QFont.Bold))
        cam_title.setStyleSheet("color: white;")
        cam_header.addWidget(cam_title)
        cam_header.addStretch()
        
        # FPS indicator (placeholder)
        self.fps_label = QLabel("30 FPS")
        self.fps_label.setFont(QFont("Segoe UI", 10))
        self.fps_label.setStyleSheet("""
            color: #00FF00;
            background-color: rgba(0, 255, 0, 0.1);
            padding: 5px 10px;
            border-radius: 10px;
        """)
        cam_header.addWidget(self.fps_label)
        
        layout.addLayout(cam_header)
        
        # Camera display
        self.camera_label = QLabel()
        self.camera_label.setMinimumSize(800, 550)
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setStyleSheet("""
            background-color: #000000;
            border-radius: 15px;
            border: 2px solid rgba(255, 255, 255, 0.1);
        """)
        layout.addWidget(self.camera_label)
        
        # Instructions bar
        instructions = QLabel("👆 Use thumb + index finger pinch gesture  |  🖐️ Left hand = Brightness  |  🖐️ Right hand = Volume")
        instructions.setFont(QFont("Segoe UI", 10))
        instructions.setAlignment(Qt.AlignCenter)
        instructions.setStyleSheet("""
            color: rgba(255, 255, 255, 0.6);
            background-color: rgba(255, 255, 255, 0.05);
            padding: 12px;
            border-radius: 10px;
        """)
        layout.addWidget(instructions)
        
        return card
    
    def _create_controls_panel(self):
        """Create the controls panel"""
        card = GlassCard()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(30, 30, 30, 30)
        layout.setSpacing(25)
        
        # --- VOLUME SECTION ---
        volume_section = self._create_control_section(
            "🔊", "VOLUME", "#00D4FF",
            "Right Hand Control"
        )
        self.volume_value = volume_section['value_label']
        self.volume_bar = volume_section['bar']
        self.volume_bar.__class__ = ModernVolumeBar
        layout.addWidget(volume_section['frame'])
        
        # Divider
        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet("background-color: rgba(255, 255, 255, 0.1);")
        layout.addWidget(divider)
        
        # --- BRIGHTNESS SECTION ---
        brightness_section = self._create_control_section(
            "☀️", "BRIGHTNESS", "#FFD700",
            "Left Hand Control"
        )
        self.brightness_value = brightness_section['value_label']
        self.brightness_bar = brightness_section['bar']
        layout.addWidget(brightness_section['frame'])
        
        # Divider
        divider2 = QFrame()
        divider2.setFixedHeight(1)
        divider2.setStyleSheet("background-color: rgba(255, 255, 255, 0.1);")
        layout.addWidget(divider2)
        
        # --- HAND DETECTION STATUS ---
        detection_frame = QFrame()
        detection_layout = QVBoxLayout(detection_frame)
        detection_layout.setContentsMargins(0, 10, 0, 0)
        
        detection_title = QLabel("🎯 Detection Status")
        detection_title.setFont(QFont("Segoe UI", 12, QFont.Bold))
        detection_title.setStyleSheet("color: white;")
        detection_layout.addWidget(detection_title)
        
        hands_layout = QHBoxLayout()
        hands_layout.setSpacing(20)
        
        # Left hand indicator
        left_hand_frame = QFrame()
        left_hand_frame.setStyleSheet("""
            QFrame {
                background-color: rgba(255, 215, 0, 0.1);
                border: 1px solid rgba(255, 215, 0, 0.3);
                border-radius: 12px;
                padding: 10px;
            }
        """)
        left_layout = QVBoxLayout(left_hand_frame)
        left_layout.setAlignment(Qt.AlignCenter)
        
        self.left_hand_icon = QLabel("🖐️")
        self.left_hand_icon.setFont(QFont("Segoe UI Emoji", 24))
        self.left_hand_icon.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.left_hand_icon)
        
        self.left_hand_label = QLabel("Left Hand")
        self.left_hand_label.setFont(QFont("Segoe UI", 10))
        self.left_hand_label.setStyleSheet("color: #FFD700;")
        self.left_hand_label.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.left_hand_label)
        
        self.left_hand_status = QLabel("Not Detected")
        self.left_hand_status.setFont(QFont("Segoe UI", 9))
        self.left_hand_status.setStyleSheet("color: rgba(255, 255, 255, 0.5);")
        self.left_hand_status.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.left_hand_status)
        
        hands_layout.addWidget(left_hand_frame)
        
        # Right hand indicator
        right_hand_frame = QFrame()
        right_hand_frame.setStyleSheet("""
            QFrame {
                background-color: rgba(0, 212, 255, 0.1);
                border: 1px solid rgba(0, 212, 255, 0.3);
                border-radius: 12px;
                padding: 10px;
            }
        """)
        right_layout = QVBoxLayout(right_hand_frame)
        right_layout.setAlignment(Qt.AlignCenter)
        
        self.right_hand_icon = QLabel("🖐️")
        self.right_hand_icon.setFont(QFont("Segoe UI Emoji", 24))
        self.right_hand_icon.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.right_hand_icon)
        
        self.right_hand_label = QLabel("Right Hand")
        self.right_hand_label.setFont(QFont("Segoe UI", 10))
        self.right_hand_label.setStyleSheet("color: #00D4FF;")
        self.right_hand_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.right_hand_label)
        
        self.right_hand_status = QLabel("Not Detected")
        self.right_hand_status.setFont(QFont("Segoe UI", 9))
        self.right_hand_status.setStyleSheet("color: rgba(255, 255, 255, 0.5);")
        self.right_hand_status.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.right_hand_status)
        
        hands_layout.addWidget(right_hand_frame)
        
        detection_layout.addLayout(hands_layout)
        layout.addWidget(detection_frame)
        
        layout.addStretch()
        
        # --- STATUS MESSAGE ---
        self.status_label = QLabel("✅ System Ready - Show your hands to control")
        self.status_label.setFont(QFont("Segoe UI", 10))
        self.status_label.setWordWrap(True)
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("""
            color: rgba(255, 255, 255, 0.7);
            background-color: rgba(255, 255, 255, 0.05);
            padding: 15px;
            border-radius: 10px;
        """)
        layout.addWidget(self.status_label)
        
        return card
    
    def _create_control_section(self, icon, title, color, subtitle):
        """Create a control section (volume/brightness)"""
        frame = QFrame()
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        
        # Header
        header = QHBoxLayout()
        
        icon_label = QLabel(icon)
        icon_label.setFont(QFont("Segoe UI Emoji", 20))
        header.addWidget(icon_label)
        
        title_layout = QVBoxLayout()
        title_label = QLabel(title)
        title_label.setFont(QFont("Segoe UI", 14, QFont.Bold))
        title_label.setStyleSheet(f"color: {color};")
        title_layout.addWidget(title_label)
        
        subtitle_label = QLabel(subtitle)
        subtitle_label.setFont(QFont("Segoe UI", 9))
        subtitle_label.setStyleSheet("color: rgba(255, 255, 255, 0.5);")
        title_layout.addWidget(subtitle_label)
        
        header.addLayout(title_layout)
        header.addStretch()
        
        # Value display
        value_label = QLabel("0%")
        value_label.setFont(QFont("Segoe UI", 36, QFont.Bold))
        value_label.setStyleSheet(f"color: {color};")
        header.addWidget(value_label)
        
        layout.addLayout(header)
        
        # Progress bar
        if "VOLUME" in title:
            bar = ModernVolumeBar()
        else:
            bar = ModernBrightnessBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        layout.addWidget(bar)
        
        return {
            'frame': frame,
            'value_label': value_label,
            'bar': bar
        }
    
    def _create_footer(self):
        """Create the footer section"""
        footer = QFrame()
        footer.setFixedHeight(40)
        footer.setStyleSheet("background: transparent;")
        
        layout = QHBoxLayout(footer)
        layout.setContentsMargins(10, 0, 10, 0)
        
        # Left side - Credits
        credits = QLabel("Made with ❤️ using MediaPipe & PyQt5")
        credits.setFont(QFont("Segoe UI", 9))
        credits.setStyleSheet("color: rgba(255, 255, 255, 0.4);")
        layout.addWidget(credits)
        
        layout.addStretch()
        
        # Right side - Version
        version = QLabel("v2.0 Modern UI")
        version.setFont(QFont("Segoe UI", 9))
        version.setStyleSheet("color: rgba(255, 255, 255, 0.4);")
        layout.addWidget(version)
        
        return footer
    
    def update_frame(self, frame):
        """Update the camera frame display"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(
            self.camera_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.camera_label.setPixmap(scaled_pixmap)
    
    def update_volume(self, value):
        """Update volume display with animation effect"""
        self.volume_value.setText(f"{value}%")
        self.volume_bar.setValue(value)
        self.current_volume = value
        
        # Update right hand status
        self.right_hand_status.setText("Active")
        self.right_hand_status.setStyleSheet("color: #00FF00;")
        
        # Reset status after delay
        QTimer.singleShot(500, lambda: self._reset_hand_status("right"))
    
    def update_brightness(self, value):
        """Update brightness display with animation effect"""
        self.brightness_value.setText(f"{value}%")
        self.brightness_bar.setValue(value)
        self.current_brightness = value
        
        # Update left hand status
        self.left_hand_status.setText("Active")
        self.left_hand_status.setStyleSheet("color: #00FF00;")
        
        # Reset status after delay
        QTimer.singleShot(500, lambda: self._reset_hand_status("left"))
    
    def _reset_hand_status(self, hand):
        """Reset hand detection status"""
        if hand == "left":
            self.left_hand_status.setText("Detected")
            self.left_hand_status.setStyleSheet("color: #FFD700;")
        else:
            self.right_hand_status.setText("Detected")
            self.right_hand_status.setStyleSheet("color: #00D4FF;")
    
    def update_status(self, status):
        """Update status message"""
        self.status_label.setText(f"⚠️ {status}")
        self.status_label.setStyleSheet("""
            color: #FF6B6B;
            background-color: rgba(255, 107, 107, 0.1);
            padding: 15px;
            border-radius: 10px;
        """)
        self.header_status.setText("Error")
        self.header_status.setStyleSheet("color: #FF6B6B; padding-left: 8px;")
        self.status_dot.color = "#FF6B6B"
    
    def closeEvent(self, event):
        """Clean up when closing"""
        self.worker.stop()
        self.worker.wait()
        event.accept()

if __name__ == "__main__":
    # Enable High DPI scaling
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    
    app = QApplication(sys.argv)
    
    # Set application-wide font
    app.setFont(QFont("Segoe UI", 10))
    
    # Set dark palette
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(15, 15, 20))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(25, 25, 30))
    palette.setColor(QPalette.AlternateBase, QColor(35, 35, 40))
    palette.setColor(QPalette.ToolTipBase, Qt.white)
    palette.setColor(QPalette.ToolTipText, Qt.white)
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(35, 35, 40))
    palette.setColor(QPalette.ButtonText, Qt.white)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Link, QColor(0, 212, 255))
    palette.setColor(QPalette.Highlight, QColor(0, 212, 255))
    palette.setColor(QPalette.HighlightedText, Qt.black)
    app.setPalette(palette)
    
    # Global stylesheet
    app.setStyleSheet("""
        QToolTip {
            color: white;
            background-color: #2E3440;
            border: 1px solid #4C566A;
            border-radius: 5px;
            padding: 5px;
        }
        QScrollBar:vertical {
            border: none;
            background-color: #1A1A1A;
            width: 10px;
            border-radius: 5px;
        }
        QScrollBar::handle:vertical {
            background-color: #3E3E3E;
            border-radius: 5px;
            min-height: 20px;
        }
        QScrollBar::handle:vertical:hover {
            background-color: #5E5E5E;
        }
    """)
    
    window = HandControlUI()
    window.show()
    sys.exit(app.exec_())
