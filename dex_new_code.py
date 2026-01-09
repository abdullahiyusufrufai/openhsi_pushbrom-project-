import time
import logging
import numpy as np
import cv2
from pathlib import Path
from picamera2 import Picamera2
import RPi.GPIO as GPIO

# ================= CONFIG =================
GPIO_PIN = 21          # Pi GPIO → Arduino D6
CAPTURE_DELAY = 2.0    # seconds after motion starts
FRAME_INTERVAL = 0.15  # seconds between frames
N_STEPS = 300          # number of scan positions
SLIT_WIDTH = 20        # pixels
OUTPUT_DIR = Path("captures")
# =========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

def detect_slit_roi(frame):
    """Detect bright slit column."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    col_sum = gray.sum(axis=0)
    slit_center = np.argmax(col_sum)

    x0 = max(0, slit_center - SLIT_WIDTH // 2)
    roi = (x0, 0, SLIT_WIDTH, gray.shape[0])

    logging.info(f"Detected slit ROI: {roi}")
    return roi


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # ---- GPIO SETUP ----
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(GPIO_PIN, GPIO.OUT, initial=GPIO.LOW)

    # ---- CAMERA SETUP ----
    cam = Picamera2()
    config = cam.create_video_configuration(
        main={"size": (1280, 720), "format": "RGB888"},
        buffer_count=4,
    )
    cam.configure(config)
    cam.start()
    time.sleep(2.0)

    logging.info("Camera initialized")

    # ---- SLIT DETECTION ----
    frame = cam.capture_array()
    roi = detect_slit_roi(frame)
    np.save(OUTPUT_DIR / "slit_detection_frame.npy", frame)

    x, y, w, h = roi

    # Container for stacking
    slit_stack = []

    # ---- SIGNAL ARDUINO TO START MOVING ----
