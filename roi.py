import time
import logging
import numpy as np
from pathlib import Path
from picamera import PiCamera
from picamera.array import PiRGBArray
from skimage import color, filters, exposure, io
from skimage.util import img_as_ubyte
import RPi.GPIO as GPIO

# ================= CONFIG =================
GPIO_PIN = 21          # Pi GPIO → Arduino D6
CAPTURE_DELAY = 2.0    # seconds after motion starts
FRAME_INTERVAL = 0.15  # seconds between frames
N_STEPS = 300          # number of scan positions
SLIT_WIDTH = 20        # pixels
OUTPUT_DIR = Path("captures")
RESOLUTION = (1280, 720)
# =========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

def detect_slit_roi(frame):
    """Detect bright slit column using advanced image processing."""
    # Convert to grayscale
    gray = color.rgb2gray(frame)
    
    # Apply Gaussian blur to reduce noise
    gray_smooth = filters.gaussian(gray, sigma=1.5)
    
    # Enhance contrast
    gray_enhanced = exposure.equalize_adapthist(gray_smooth, clip_limit=0.03)
    
    # Sum columns to find brightest vertical strip
    col_sum = gray_enhanced.sum(axis=0)
    
    # Apply additional smoothing to column sums
    col_sum_smooth = filters.gaussian(col_sum, sigma=2.0)
    
    # Find brightest column
    slit_center = np.argmax(col_sum_smooth)
    x0 = max(0, slit_center - SLIT_WIDTH // 2)
    roi = (x0, 0, SLIT_WIDTH, gray.shape[0])
    logging.info(f"Detected slit ROI: {roi} (brightness: {col_sum_smooth[slit_center]:.2f})")
    return roi

def enhance_frame(frame):
    """Optional: Enhance frame quality before extraction."""
    # Adjust gamma for better visibility
    enhanced = exposure.adjust_gamma(frame, gamma=1.2)
    # Slight contrast enhancement
    enhanced = exposure.rescale_intensity(enhanced)
    return enhanced

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # ---- GPIO SETUP ----
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(GPIO_PIN, GPIO.OUT, initial=GPIO.LOW)
    
    # ---- CAMERA SETUP ----
    cam = PiCamera()
    cam.resolution = RESOLUTION
    cam.framerate = 30
    cam.iso = 200  # Lower ISO for less noise
    cam.exposure_mode = 'auto'
    cam.awb_mode = 'auto'
    
    raw_capture = PiRGBArray(cam, size=RESOLUTION)
    
    # Allow camera to warm up
    time.sleep(2.0)
    logging.info("Camera initialized")
    
    # ---- SLIT DETECTION ----
    cam.capture(raw_capture, format="rgb")
    frame = raw_capture.array.astype(np.float64) / 255.0  # Normalize to [0, 1]
    roi = detect_slit_roi(frame)
    
    # Save detection frame for reference
    detection_frame_uint8 = img_as_ubyte(frame)
    io.imsave(OUTPUT_DIR / "slit_detection_frame.png", detection_frame_uint8)
    
    x, y, w, h = roi
    
    # Clear the stream for next capture
    raw_capture.truncate(0)
    
    # Container for stacking
    slit_stack = []
    
    # ---- SIGNAL ARDUINO TO START MOVING ----
    logging.info("Sending trigger signal to Arduino")
    GPIO.output(GPIO_PIN, GPIO.HIGH)
    time.sleep(0.1)
    GPIO.output(GPIO_PIN, GPIO.LOW)
    
    # Wait for motion to start
    time.sleep(CAPTURE_DELAY)
    logging.info(f"Starting capture of {N_STEPS} frames")
    
    # ---- CAPTURE SLIT STRIPS ----
    for step in range(N_STEPS):
        start_time = time.time()
        
        # Capture frame
        raw_capture.truncate(0)
        cam.capture(raw_capture, format="rgb")
        frame = raw_capture.array.astype(np.float64) / 255.0
        
        # Optional: enhance frame quality
        # frame = enhance_frame(frame)
        
        # Extract slit region
        slit_strip = frame[y:y+h, x:x+w]
        slit_stack.append(slit_strip)
        
        if step % 50 == 0:
            logging.info(f"Captured frame {step}/{N_STEPS}")
        
        # Maintain timing
        elapsed = time.time() - start_time
        time.sleep(max(0, FRAME_INTERVAL - elapsed))
    
    logging.info("Capture complete. Assembling slit-scan image...")
    
    # ---- ASSEMBLE FINAL IMAGE ----
    slit_scan_array = np.hstack(slit_stack)
    
    # Apply final image enhancement
    slit_scan_enhanced = exposure.adjust_gamma(slit_scan_array, gamma=1.1)
    slit_scan_enhanced = exposure.rescale_intensity(slit_scan_enhanced)
    
    # Convert to uint8 and save
    slit_scan_uint8 = img_as_ubyte(slit_scan_enhanced)
    output_path = OUTPUT_DIR / f"slit_scan_{int(time.time())}.png"
    io.imsave(output_path, slit_scan_uint8)
    logging.info(f"Saved: {output_path} (size: {slit_scan_uint8.shape})")
    
    # Save raw version without enhancement
    raw_output_path = OUTPUT_DIR / f"slit_scan_raw_{int(time.time())}.png"
    io.imsave(raw_output_path, img_as_ubyte(slit_scan_array))
    logging.info(f"Saved raw: {raw_output_path}")
    
    # ---- CLEANUP ----
    cam.close()
    GPIO.cleanup()
    logging.info("Done!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.info("Interrupted by user")
        GPIO.cleanup()
    except Exception as e:
        logging.error(f"Error: {e}")
        GPIO.cleanup()
        raise
