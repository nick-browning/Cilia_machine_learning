#Initial Cilia Tracking 

#pip install opencv-python-headless

import cv2
import numpy as np
import os
from IPython.display import display, Image

from google.colab import drive
drive.mount('/content/drive')


# === CONFIGURATION ===
VIDEO_PATH  = "/content/drive/MyDrive/Machine Learning/Sample videos/Control_nasal_video3.mp4"
TRUE_FPS    = 500
CALIBRATION = 0.20   # µm per pixel
CBF_HZ = 7.78      # Manual input, depending on the calculated CBF for the corresponding video

# === ROI coordinates ===
roi_y1, roi_y2 = 300, 350
roi_x1, roi_x2 = 325, 450

# === Farneback optical flow parameters ===
farn_params = dict(
    pyr_scale  = 0.5,   # image pyramid scale (0.5 = classical)
    levels     = 3,     # number of pyramid levels
    winsize    = 15,    # averaging window size — larger = smoother but less detail
    iterations = 3,     # iterations per pyramid level
    poly_n     = 5,     # pixel neighbourhood size for polynomial expansion
    poly_sigma = 1.2,   # standard deviation of Gaussian for polynomial expansion
    flags      = 0
)

# === Open video ===
cap = cv2.VideoCapture(VIDEO_PATH)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# === Read first frame and convert to greyscale ===
ret, frame = cap.read()
if not ret:
    print("ERROR: Could not read first frame")
    cap.release()
    exit()

prev_grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# === Storage for per-frame results ===
frame_numbers   = []
peak_motion     = []    # maximum motion in ROI per frame (µm)
p95_motion      = []    # 95th percentile motion in ROI per frame (µm)
mean_motion     = []    # mean motion in ROI per frame (µm) — for reference

print(f"Running optical flow on {frame_count} frames...")
print(f"ROI: y={roi_y1}:{roi_y2}, x={roi_x1}:{roi_x2}  "
      f"({(roi_x2-roi_x1)*CALIBRATION:.1f} x {(roi_y2-roi_y1)*CALIBRATION:.1f} µm)")
print()

frame_num = 1
while True:
    ret, frame = cap.read()
    if not ret:
        break   # end of video

    curr_grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # === OPTICAL FLOW — the core calculation ===
    # Takes two consecutive greyscale frames
    # Returns a flow array: shape (height, width, 2)
    # flow[:,:,0] = horizontal displacement (dx) per pixel
    # flow[:,:,1] = vertical displacement (dy) per pixel
    flow = cv2.calcOpticalFlowFarneback(
        prev_grey, curr_grey, None, **farn_params
    )

    # === Crop flow to ROI ===
    roi_flow = flow[roi_y1:roi_y2, roi_x1:roi_x2]

    # === Calculate motion magnitude from dx and dy ===
    # Pythagoras: magnitude = sqrt(dx² + dy²)
    # cv2.cartToPolar does exactly this for every pixel simultaneously
    dx = roi_flow[:, :, 0]
    dy = roi_flow[:, :, 1]
    magnitude, _ = cv2.cartToPolar(dx, dy)

    # Convert from pixels to micrometres
    magnitude_um = ((magnitude * CALIBRATION) * TRUE_FPS) / (2 * np.pi * CBF_HZ)

    # === Store per-frame statistics ===
    frame_numbers.append(frame_num)
    peak_motion.append(float(magnitude_um.max()))
    p95_motion.append(float(np.percentile(magnitude_um, 95)))
    mean_motion.append(float(magnitude_um.mean()))

    # Update previous frame
    prev_grey = curr_grey
    frame_num += 1

cap.release()

# === Convert to numpy arrays for analysis ===
frame_numbers = np.array(frame_numbers)
peak_motion   = np.array(peak_motion)
p95_motion    = np.array(p95_motion)
mean_motion   = np.array(mean_motion)

print(f"Frames processed: {len(frame_numbers)}")
print()

# === OUTLIER FILTER — remove debris/mucus spike frames ===
# Any frame where peak motion > mean + 3SD is flagged
peak_mean = peak_motion.mean()
peak_sd   = peak_motion.std()
outlier_threshold = peak_mean + 3 * peak_sd
clean_mask = peak_motion <= outlier_threshold
n_outliers = (~clean_mask).sum()

peak_clean = peak_motion[clean_mask]
p95_clean  = p95_motion[clean_mask]

print(f"=== Outlier detection ===")
print(f"  Threshold (mean + 3SD): {outlier_threshold:.3f} µm")
print(f"  Frames flagged:         {n_outliers} of {len(frame_numbers)}")
print(f"  Frames retained:        {clean_mask.sum()}")
print()

# === AMPLITUDE AND MOTION STATISTICS ===
print(f"=== Motion statistics (clean frames only) ===")
print(f"  Peak motion — max:          {peak_clean.max():.3f} µm  <- amplitude")
print(f"  Peak motion — mean:         {peak_clean.mean():.3f} µm")
print(f"  Peak motion — SD:           {peak_clean.std():.3f} µm")
print(f"  Peak motion — CV:           {peak_clean.std()/peak_clean.mean()*100:.1f}%")
print()
print(f"  95th percentile — max:      {p95_clean.max():.3f} µm")
print(f"  95th percentile — mean:     {p95_clean.mean():.3f} µm")
print()


# === SUMMARY ROW — what goes into your master CSV ===
print(f"=== Feature row for master CSV ===")
print(f"  amplitude_um (max peak):          {peak_clean.max():.3f}")
print(f"  amplitude_um (mean p95):          {p95_clean.mean():.3f}")
print(f"  motion_cv_pct:                    {peak_clean.std()/peak_clean.mean()*100:.1f}")
print(f"  cbf_hz (manual calculation):      {CBF_HZ:.2f}")
print(f"  n_frames_analysed:                {clean_mask.sum()}")
print(f"  n_outlier_frames:                 {n_outliers}")
