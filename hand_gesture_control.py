import cv2
import mediapipe as mp
import pyautogui
import math
from ctypes import cast, POINTER
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

# ------------------ Audio Setup ------------------
devices = AudioUtilities.GetSpeakers()
interface = devices.EndpointVolume
volume = cast(interface, POINTER(IAudioEndpointVolume))
minVol, maxVol = volume.GetVolumeRange()[:2]

# ------------------ MediaPipe Hands Setup ------------------
base_options = BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO
)
landmarker = vision.HandLandmarker.create_from_options(options)

# ------------------ Camera Setup ------------------
cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()

# ------------------ Main Loop ------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = landmarker.detect_for_video(mp_image, int(cap.get(cv2.CAP_PROP_POS_MSEC)))

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        h, w, _ = frame.shape

        def lm_xy(i):
            return int(lm[i].x * w), int(lm[i].y * h)

        # Thumb and index distance → volume
        x1, y1 = lm_xy(4)
        x2, y2 = lm_xy(8)
        dist = math.hypot(x2 - x1, y2 - y1)

        vol = minVol + (dist - 20) * (maxVol - minVol) / (200 - 20)
        vol = max(minVol, min(maxVol, vol))
        volume.SetMasterVolumeLevel(vol, None)

        # Mouse movement
        ix, iy = lm_xy(8)
        pyautogui.moveTo(screen_w * ix / w, screen_h * iy / h)

        # Click gesture (index + middle finger)
        x3, y3 = lm_xy(12)
        if math.hypot(x3 - x2, y3 - y2) < 30:
            pyautogui.click()

    cv2.imshow("Hand Gesture Control", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()


