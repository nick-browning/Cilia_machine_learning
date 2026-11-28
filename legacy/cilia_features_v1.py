"""
Cilia tracking: ciliary beat frequency (CBF), beat amplitude and beat velocity
from high-speed video microscopy (HSVM) of nasal / airway epithelium.

Built for comparing PCD (primary ciliary dyskinesia) patients against controls,
where cilia may be immotile, stiff with reduced amplitude, hyper-frequent, or
dyskinetic (irregular). The features written to results/master_features.csv
are intended as inputs to the cilia machine-learning model.

Run in VS Code
--------------
1. Select the interpreter: Cmd+Shift+P -> "Python: Select Interpreter" -> .venv
2. Either edit the CONFIG block below and press the Run button, or use the terminal:

    .venv/bin/python cilia_tracking.py --video "videos/Control_nasal_video3.mp4" --roi 325 300 125 50
    .venv/bin/python cilia_tracking.py --video "videos/patient1.mp4" --select-roi --label PCD
    .venv/bin/python cilia_tracking.py --video videos/ --label control         # whole folder

ROIs picked with --select-roi are saved to rois.csv and reused next time.

Method summary (see CLAUDE.md for detail)
-----------------------------------------
* Dense optical flow (DIS by default, Farneback optional) between consecutive frames in a padded ROI.
* Velocity (µm/s)   = flow (px/frame) x calibration (µm/px) x true fps.
* CBF (Hz)          = per-pixel Welch spectrum of the velocity projected on that
                      pixel's main axis of motion (peak taken from the displacement
                      spectrum); median over beating pixels.
                      Measured automatically, no manual CBF needed.
* Beating pixels    = clear spectral peak, motion above min_amplitude_um, and a
                      frequency consistent with neighbouring pixels. Gives
                      motile_fraction (PCD: often low / zero).
* Amplitude (µm)    = peak-to-peak displacement per beat cycle of points
                      tracked (Lagrangian) through the flow field, measured along
                      each point's main axis of motion. Reported as the 90th
                      percentile across tracked points (~cilia-tip sweep) and the
                      median. A velocity-spectrum estimate is given as a cross-check.
* Velocity (µm/s)   = peak speed of tracked points, plus stroke velocity
                      (2 x amplitude x CBF) and mean Eulerian speed.
* Frames with debris / mucus / focus jumps are flagged with a robust (median/MAD)
  outlier test and excluded from the velocity statistics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy import signal
from scipy.ndimage import map_coordinates, median_filter

PROJECT_DIR = Path(__file__).resolve().parent.parent  # legacy/ -> project root

# =============================================================================
# CONFIG: used when the script is run with no command-line arguments
# (e.g. the VS Code Run button). Command-line options override these.
# =============================================================================
CONFIG = dict(
    video="videos/Control_nasal_video3.mp4",  # file OR folder of videos (relative to this folder or absolute)
    roi=(325, 300, 125, 50),   # (x, y, width, height) in pixels; None -> use rois.csv / pick interactively
    select_roi=False,          # True -> draw the ROI with the mouse
    true_fps=500.0,            # real acquisition frame rate (the file's fps tag is often wrong for HSVM)
    um_per_px=0.20,            # spatial calibration, µm per pixel
    label="",                  # e.g. "PCD" / "control" (goes into master CSV for ML)
    subject_id="",             # optional patient / donor id
    cbf_override=None,         # set a number (Hz) to force CBF instead of measuring it
)


@dataclass
class Settings:
    true_fps: float = 500.0
    um_per_px: float = 0.20

    # frame range
    start_frame: int = 0
    max_frames: int | None = None       # None -> whole video

    # preprocessing
    pre_blur_sigma: float = 1.0         # Gaussian blur (px) to suppress sensor noise; 0 = off
    use_clahe: bool = False             # local contrast enhancement for low-contrast videos

    # optical flow: "dis" (OpenCV Dense Inverse Search, default: best amplitude accuracy in
    # synthetic validation) or "farneback" (the original method; Farneback params below)
    flow_method: str = "dis"
    dis_patch_size: int = 8
    pyr_scale: float = 0.5
    levels: int = 3
    winsize: int = 11                   # Farneback only; smaller than 15 so thin cilia are not averaged away
    iterations: int = 3
    poly_n: int = 5
    poly_sigma: float = 1.1

    # CBF / beating detection
    cbf_min_hz: float = 2.0             # PCD cilia can beat slowly...
    cbf_max_hz: float = 45.0            # ...or hyper-frequently (e.g. DNAH11)
    nperseg_s: float = 1.0              # Welch segment length in seconds (sets freq. resolution)
    peak_fraction_min: float = 0.12     # min. share of band power in the spectral peak for a "beating" pixel
    min_amplitude_um: float = 0.25      # motion smaller than this is treated as noise / immotile
    coherence_px: int = 5               # neighbourhood (px) for the spatial frequency-coherence test
    coherence_tol: float = 0.15         # pixel CBF must be within 15% of its neighbourhood median
    min_motile_fraction: float = 0.03   # below this share of beating pixels the ROI is called immotile
    cbf_override: float | None = None

    # tracking
    seed_spacing_px: int = 2            # grid spacing of tracked points inside the ROI
    track_highpass_frac: float = 0.4    # drift removal: high-pass cutoff = this x CBF
    track_lowpass_mult: float = 3.0     # jitter removal: low-pass cutoff = this x CBF (keeps 2 harmonics)

    # outlier frames (debris, mucus, focus jumps)
    outlier_z: float = 6.0              # robust z-score (median/MAD) on per-frame ROI speed...
    outlier_min_ratio: float = 2.0      # ...and at least this many times the median frame speed
    outlier_speed_min_px: float = 1.0   # ...and at least this many px/frame above it (ignores noise)
    outlier_diff_ratio: float = 1.3     # intensity-change test: x median frame-to-frame difference
    outlier_diff_min: float = 2.0       # ...and at least this many grey levels above it (ignores
                                        #    MP4 keyframe flicker in static / immotile videos)
    outlier_dilate: int = 2             # also drop this many frames either side of an event

    # output
    save_plots: bool = True


# =============================================================================
# Video I/O
# =============================================================================
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg", ".tif", ".tiff"}


def to_grey(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        g = frame
    elif frame.shape[2] == 4:
        g = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    else:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if g.dtype != np.uint8:  # 16-bit TIFF stacks from scientific cameras
        g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return g


def iter_frames(path: Path, start: int = 0, max_frames: int | None = None):
    """Yield greyscale uint8 frames from a video file or multi-page TIFF."""
    if path.suffix.lower() in (".tif", ".tiff"):
        ok, pages = cv2.imreadmulti(str(path), flags=cv2.IMREAD_UNCHANGED)
        if not ok:
            raise IOError(f"Could not read TIFF stack: {path}")
        end = len(pages) if max_frames is None else min(len(pages), start + max_frames)
        for p in pages[start:end]:
            yield to_grey(p)
        return

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {path}")
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    n = 0
    try:
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            yield to_grey(frame)
            n += 1
    finally:
        cap.release()


def container_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    cap.release()
    return float(fps or 0.0)


# =============================================================================
# ROI handling
# =============================================================================
ROI_FILE = PROJECT_DIR / "rois.csv"


def load_roi_file() -> dict[str, tuple[int, int, int, int]]:
    rois = {}
    if ROI_FILE.exists():
        with open(ROI_FILE, newline="") as f:
            for row in csv.DictReader(f):
                rois[row["video"]] = tuple(int(row[k]) for k in ("x", "y", "w", "h"))
    return rois


def save_roi(video: Path, roi: tuple[int, int, int, int]) -> None:
    rois = load_roi_file()
    rois[video.name] = tuple(int(v) for v in roi)
    with open(ROI_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "x", "y", "w", "h"])
        for name, r in sorted(rois.items()):
            w.writerow([name, *r])


def activity_preview(path: Path, settings: Settings, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """First frame plus a temporal-std 'motion map' that highlights beating cilia."""
    frames = np.array(list(iter_frames(path, settings.start_frame, n)), dtype=np.float32)
    if frames.size == 0:
        raise IOError(f"No frames read from {path}")
    first = frames[0].astype(np.uint8)
    std = frames.std(axis=0)
    std = cv2.normalize(std, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return first, std


def select_roi_interactive(path: Path, settings: Settings) -> tuple[int, int, int, int]:
    first, std = activity_preview(path, settings)
    heat = cv2.applyColorMap(std, cv2.COLORMAP_INFERNO)
    base = cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
    view = cv2.addWeighted(base, 0.55, heat, 0.45, 0)
    title = f"{path.name}: drag ROI over beating cilia (bright = motion), ENTER to accept, C to cancel"
    x, y, w, h = cv2.selectROI(title, view, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    if w == 0 or h == 0:
        raise SystemExit("ROI selection cancelled.")
    return int(x), int(y), int(w), int(h)


# =============================================================================
# Core analysis
# =============================================================================
def _preprocess(g: np.ndarray, s: Settings, clahe) -> np.ndarray:
    if clahe is not None:
        g = clahe.apply(g)
    if s.pre_blur_sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), s.pre_blur_sigma)
    return g


def _robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / (mad if mad > 1e-12 else 1e-12)


def _principal_projection(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Project 2-D signals (T, P) onto each column's main axis of variation."""
    vx = vx - vx.mean(axis=0)
    vy = vy - vy.mean(axis=0)
    sxx = (vx * vx).mean(axis=0)
    syy = (vy * vy).mean(axis=0)
    sxy = (vx * vy).mean(axis=0)
    phi = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    return vx * np.cos(phi) + vy * np.sin(phi)


def _band_power(cum: np.ndarray, freqs: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Integrated power between per-column freq limits using a cumulative PSD (F, P)."""
    i_lo = np.clip(np.searchsorted(freqs, lo, side="left"), 0, len(freqs) - 1)
    i_hi = np.clip(np.searchsorted(freqs, hi, side="right") - 1, 0, len(freqs) - 1)
    cols = np.arange(cum.shape[1])
    below = np.where(i_lo > 0, cum[np.maximum(i_lo - 1, 0), cols], 0.0)
    return cum[i_hi, cols] - below


def analyse_video(path: Path, roi: tuple[int, int, int, int], s: Settings,
                  out_dir: Path, label: str = "", subject_id: str = "") -> dict:
    x0, y0, w, h = roi
    fps, cal = s.true_fps, s.um_per_px
    pad = max(2 * s.winsize, 20)

    # ---------- read frames, crop to padded ROI ----------
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if s.use_clahe else None
    crops, full_first = [], None
    for g in iter_frames(path, s.start_frame, s.max_frames):
        if full_first is None:
            full_first = g.copy()
            H, W = g.shape
            if x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H:
                raise ValueError(f"ROI {roi} lies outside the {W}x{H} frame of {path.name}")
            px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
            px1, py1 = min(W, x0 + w + pad), min(H, y0 + h + pad)
            ox, oy = x0 - px0, y0 - py0  # ROI offset inside the padded crop
        crops.append(_preprocess(g[py0:py1, px0:px1], s, clahe))
    n_frames = len(crops)
    if n_frames < int(2 * fps / s.cbf_min_hz) // 2 or n_frames < 32:
        raise ValueError(f"{path.name}: only {n_frames} frames, too short for spectral analysis")

    print(f"  {n_frames} frames, ROI x={x0} y={y0} w={w} h={h} "
          f"({w * cal:.1f} x {h * cal:.1f} µm), {fps:g} fps, {cal} µm/px")

    farn = dict(pyr_scale=s.pyr_scale, levels=s.levels, winsize=s.winsize,
                iterations=s.iterations, poly_n=s.poly_n, poly_sigma=s.poly_sigma, flags=0)

    # ---------- tracked points (Lagrangian) ----------
    gy, gx = np.mgrid[0:h:s.seed_spacing_px, 0:w:s.seed_spacing_px]
    seed_roi_xy = np.stack([gx.ravel(), gy.ravel()], axis=1)  # in ROI coordinates
    pts = seed_roi_xy.astype(np.float64) + [ox, oy]           # in crop coordinates
    traj = np.empty((n_frames, len(pts), 2), dtype=np.float32)
    traj[0] = pts
    lost = np.zeros(len(pts), dtype=bool)
    ch, cw = crops[0].shape

    # ---------- optical flow ----------
    T = n_frames - 1
    vx = np.empty((T, h, w), dtype=np.float32)
    vy = np.empty((T, h, w), dtype=np.float32)
    frame_diff = np.empty(T, dtype=np.float32)  # mean |intensity change| in ROI, for debris detection
    flow = None
    if s.flow_method == "dis":
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(0)
        dis.setPatchSize(s.dis_patch_size)
        dis.setPatchStride(max(1, s.dis_patch_size // 2))
    step_print = max(1, T // 10)
    for t in range(T):
        if s.flow_method == "dis":
            flow = dis.calc(crops[t], crops[t + 1], None)
        else:
            flow = cv2.calcOpticalFlowFarneback(crops[t], crops[t + 1], flow, **farn)
        a_, b_ = crops[t][oy:oy + h, ox:ox + w], crops[t + 1][oy:oy + h, ox:ox + w]
        frame_diff[t] = np.abs(b_.astype(np.int16) - a_.astype(np.int16)).mean()
        vx[t] = flow[oy:oy + h, ox:ox + w, 0]
        vy[t] = flow[oy:oy + h, ox:ox + w, 1]
        # advect tracked points with bilinear-sampled flow
        coords = [pts[:, 1], pts[:, 0]]
        dxp = map_coordinates(flow[:, :, 0], coords, order=1, mode="nearest")
        dyp = map_coordinates(flow[:, :, 1], coords, order=1, mode="nearest")
        pts = pts + np.stack([dxp, dyp], axis=1)
        lost |= (pts[:, 0] < 1) | (pts[:, 0] > cw - 2) | (pts[:, 1] < 1) | (pts[:, 1] > ch - 2)
        traj[t + 1] = pts
        if (t + 1) % step_print == 0:
            print(f"    optical flow {100 * (t + 1) / T:5.1f}%", end="\r")
    print(" " * 40, end="\r")
    del crops

    # px/frame -> µm/s
    k = cal * fps
    vx *= k
    vy *= k
    speed = np.sqrt(vx * vx + vy * vy)  # (T, h, w)

    # ---------- outlier frames ----------
    frame_p95 = np.percentile(speed.reshape(T, -1), 95, axis=1)
    # flag a frame only if it is both statistically extreme AND clearly faster than usual
    # (steady beating has a tiny MAD, so the z-score alone gives false positives)
    # Two tests: sudden speed bursts, and sudden intensity changes (debris / mucus / focus jumps
    # change the image far more than beating does; flow often under-reads very fast debris).
    med95 = np.median(frame_p95)
    outlier = (((_robust_z(frame_p95) > s.outlier_z) & (frame_p95 > s.outlier_min_ratio * med95)
                & (frame_p95 - med95 > s.outlier_speed_min_px * cal * fps))
               | ((_robust_z(frame_diff) > s.outlier_z)
                  & (frame_diff > s.outlier_diff_ratio * np.median(frame_diff))
                  & (frame_diff - np.median(frame_diff) > s.outlier_diff_min)))
    if outlier.any() and s.outlier_dilate > 0:  # flow is unreliable just before / after an event
        k = 2 * s.outlier_dilate + 1
        outlier = np.convolve(outlier.astype(float), np.ones(k), mode="same") > 0
    clean = ~outlier

    # ---------- per-pixel spectra ----------
    P = h * w
    proj = _principal_projection(vx.reshape(T, P), vy.reshape(T, P))
    nperseg = int(min(T, max(64, round(s.nperseg_s * fps))))
    nfft = int(max(nperseg, 2 ** math.ceil(math.log2(fps / 0.05))))  # ~0.05 Hz interpolated grid
    freqs, psd = signal.welch(proj, fs=fps, nperseg=nperseg, noverlap=nperseg // 2,
                              nfft=nfft, detrend="linear", axis=0)
    del proj
    df = freqs[1] - freqs[0]
    band = (freqs >= s.cbf_min_hz) & (freqs <= s.cbf_max_hz)
    fb, pb = freqs[band], psd[band]
    cum = np.cumsum(pb, axis=0) * df
    band_total = cum[-1]

    res = fps / nperseg  # true spectral resolution

    # 1) beating detection on the velocity spectrum (white-ish noise -> no false low-f peaks)
    vpeak_f = fb[np.argmax(pb, axis=0)]
    half = np.maximum(1.5 * res, 0.1 * vpeak_f)
    vpeak_pow = _band_power(cum, fb, vpeak_f - half, vpeak_f + half)
    peak_fraction = vpeak_pow / np.maximum(band_total, 1e-30)

    # 2) frequency from the displacement spectrum (velocity PSD / (2*pi*f)^2). Velocity power
    #    scales with f^2, which would bias CBF towards the fastest cilia in mixed / dyskinetic fields.
    disp = pb / (2 * np.pi * fb[:, None]) ** 2
    peak_f = fb[np.argmax(disp, axis=0)]
    half = np.maximum(1.5 * res, 0.1 * peak_f)
    peak_pow = _band_power(cum, fb, peak_f - half, peak_f + half)
    # velocity-spectrum amplitude: peak-to-peak displacement of a sinusoid with this velocity variance
    amp_vel = np.sqrt(2 * peak_pow) / (np.pi * np.maximum(peak_f, 1e-6))

    vamp = np.sqrt(2 * vpeak_pow) / (np.pi * vpeak_f)  # amplitude at the velocity peak (noise-robust)

    # 3) spatial coherence: real cilia drive patches of pixels at the same frequency, sensor
    #    noise gives each pixel an unrelated random peak.
    fmap = peak_f.reshape(h, w)
    fmed = median_filter(fmap, size=s.coherence_px, mode="nearest").ravel()
    coherent = np.abs(peak_f - fmed) <= s.coherence_tol * np.maximum(fmed, 1e-6)

    beating = ((peak_fraction >= s.peak_fraction_min) & (vamp >= s.min_amplitude_um)
               & (amp_vel >= s.min_amplitude_um) & coherent)
    motile_fraction = float(beating.mean())
    immotile = motile_fraction < s.min_motile_fraction

    # noise floor = typical speed of non-beating pixels; only meaningful if enough of them exist
    noise_px = ~beating
    noise_speed = (float(np.median(speed.reshape(T, P)[clean][:, noise_px]))
                   if noise_px.mean() >= 0.2 else float("nan"))

    if s.cbf_override:
        cbf = float(s.cbf_override)
        cbf_source = "manual"
    elif not immotile:
        cbf = float(np.median(peak_f[beating]))
        cbf_source = "measured"
    else:
        cbf = 0.0
        cbf_source = "immotile"

    if beating.any():
        cbf_q1, cbf_q3 = np.percentile(peak_f[beating], [25, 75])
        mean_psd = pb[:, beating].mean(axis=1)
    else:
        cbf_q1 = cbf_q3 = float("nan")
        mean_psd = pb.mean(axis=1)
    cbf_global = float(fb[np.argmax(mean_psd)])
    # beat regularity: share of the average spectrum's power in its main peak (low = dyskinetic)
    gh = max(1.5 * res, 0.1 * cbf_global)
    gmask = (fb >= cbf_global - gh) & (fb <= cbf_global + gh)
    spectral_regularity = float(mean_psd[gmask].sum() / max(mean_psd.sum(), 1e-30))

    # ---------- amplitude & velocity from tracked points ----------
    seed_pix = seed_roi_xy[:, 1] * w + seed_roi_xy[:, 0]
    use = beating[seed_pix] & ~lost
    amp_pts = np.array([])
    peak_speed_pts = np.array([])
    traj_hp = None
    if use.any() and cbf > 0:
        xy = traj[:, use, :].astype(np.float64) * cal  # µm
        # band-pass: high-pass removes tracking drift, low-pass removes frame-to-frame jitter
        # (which would otherwise inflate velocities when differentiating positions)
        f_lo = s.track_highpass_frac * cbf
        f_hi = min(s.track_lowpass_mult * cbf, 0.45 * fps)
        sos = signal.butter(2, [f_lo, f_hi], btype="bandpass", fs=fps, output="sos")
        xy = signal.sosfiltfilt(sos, xy, axis=0)
        along = _principal_projection(xy[:, :, 0], xy[:, :, 1])  # (N, n_pts)
        period = max(2, int(round(fps / cbf)))
        n_cyc = len(along) // period
        if n_cyc >= 1:
            cyc = along[: n_cyc * period].reshape(n_cyc, period, -1)
            pp = cyc.max(axis=1) - cyc.min(axis=1)  # (n_cyc, n_pts)
            if not clean.all():
                # drop cycles that contain outlier frames
                fr_ok = np.concatenate([[True], clean])[: n_cyc * period].reshape(n_cyc, period).all(axis=1)
                if fr_ok.any():
                    pp = pp[fr_ok]
            amp_pts = np.median(pp, axis=0)
        v = np.gradient(xy, axis=0) * fps
        sp = np.sqrt((v ** 2).sum(axis=2))
        sp = sp[np.concatenate([[True], clean])]  # drop outlier frames
        peak_speed_pts = np.percentile(sp, 95, axis=0)
        traj_hp = along

    if immotile:  # don't report metrics driven by the few stray "beating" pixels
        amp_pts = peak_speed_pts = np.array([])
        traj_hp = None

    def pct(a, q):
        return float(np.percentile(a, q)) if len(a) else 0.0

    beat_speed = speed.reshape(T, P)[clean][:, beating] if beating.any() else np.zeros((1, 1))
    summary = dict(
        video=path.name,
        subject_id=subject_id,
        label=label,
        status="immotile" if immotile else "motile",
        cbf_hz=round(cbf, 3),
        cbf_source=cbf_source,
        cbf_iqr_hz=round(float(cbf_q3 - cbf_q1), 3) if not immotile else 0.0,
        cbf_spectrum_peak_hz=round(cbf_global, 3),
        spectral_regularity=round(spectral_regularity, 4),
        motile_fraction=round(motile_fraction, 4),
        amplitude_p90_um=round(pct(amp_pts, 90), 3),
        amplitude_median_um=round(pct(amp_pts, 50), 3),
        amplitude_vel_p90_um=round(pct(amp_vel[beating], 90), 3) if not immotile else 0.0,
        peak_velocity_p90_um_s=round(pct(peak_speed_pts, 90), 2),
        peak_velocity_median_um_s=round(pct(peak_speed_pts, 50), 2),
        stroke_velocity_um_s=round(2 * pct(amp_pts, 90) * cbf, 2),
        mean_speed_um_s=round(float(beat_speed.mean()), 2) if not immotile else 0.0,
        noise_speed_um_s="" if math.isnan(noise_speed) else round(noise_speed, 2),
        n_tracked_points=int(use.sum()),
        n_frames=int(n_frames),
        n_outlier_frames=int(outlier.sum()),
        roi_x=x0, roi_y=y0, roi_w=w, roi_h=h,
        true_fps=fps, um_per_px=cal,
        analysed_at=datetime.now().isoformat(timespec="seconds"),
    )

    # ---------- save outputs ----------
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(dict(summary=summary, settings=asdict(s)), f, indent=2)

    t_s = np.arange(1, n_frames) / fps
    with open(out_dir / "per_frame.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "mean_speed_beating_um_s", "p95_speed_roi_um_s", "outlier"])
        mean_beat = speed.reshape(T, P)[:, beating].mean(axis=1) if beating.any() else np.zeros(T)
        for i in range(T):
            wr.writerow([i + 1 + s.start_frame, f"{t_s[i]:.5f}", f"{mean_beat[i]:.3f}",
                         f"{frame_p95[i]:.3f}", int(outlier[i])])

    if s.save_plots:
        _save_plots(out_dir, path.name, full_first, roi, summary, peak_f, beating, h, w,
                    fb, mean_psd, t_s, frame_p95, outlier, traj_hp, amp_pts, fps)
    return summary


def _save_plots(out_dir, name, first, roi, sm, peak_f, beating, h, w,
                fb, mean_psd, t_s, frame_p95, outlier, traj_hp, amp_pts, fps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x0, y0, rw, rh = roi
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle(f"{name}  |  {sm['status']}  |  CBF {sm['cbf_hz']:.2f} Hz  |  "
                 f"amplitude {sm['amplitude_p90_um']:.2f} µm  |  "
                 f"peak velocity {sm['peak_velocity_p90_um_s']:.0f} µm/s  |  "
                 f"motile {100 * sm['motile_fraction']:.0f}%", fontsize=12)

    a = ax[0, 0]
    a.imshow(first, cmap="gray")
    a.add_patch(plt.Rectangle((x0, y0), rw, rh, fill=False, ec="#e8590c", lw=1.5))
    a.set_title("First frame + ROI")
    a.axis("off")

    a = ax[0, 1]
    cmap_img = np.where(beating, peak_f, np.nan).reshape(h, w)
    im = a.imshow(cmap_img, cmap="viridis", interpolation="nearest")
    fig.colorbar(im, ax=a, fraction=0.046, label="Hz")
    a.set_title("CBF map (blank = not beating)")
    a.axis("off")

    a = ax[0, 2]
    a.plot(fb, mean_psd / max(mean_psd.max(), 1e-30), color="#1c7ed6", lw=1.2)
    if sm["cbf_hz"] > 0:
        a.axvline(sm["cbf_hz"], color="#e8590c", ls="--", lw=1, label=f"CBF {sm['cbf_hz']:.2f} Hz")
        a.legend(frameon=False)
    a.set_xlabel("Frequency (Hz)")
    a.set_ylabel("Relative power")
    a.set_title("Mean velocity spectrum (beating pixels)")

    a = ax[1, 0]
    a.plot(t_s, frame_p95, color="#495057", lw=0.7)
    if outlier.any():
        a.scatter(t_s[outlier], frame_p95[outlier], color="#e03131", s=10, label="outlier frames", zorder=3)
        a.legend(frameon=False)
    a.set_xlabel("Time (s)")
    a.set_ylabel("µm/s")
    a.set_title("ROI speed (95th percentile per frame)")

    a = ax[1, 1]
    if traj_hp is not None and traj_hp.shape[1]:
        order = np.argsort(amp_pts)[::-1] if len(amp_pts) else np.arange(traj_hp.shape[1])
        pick = order[np.linspace(0, max(len(order) // 2, 1) - 1, min(4, len(order))).astype(int)]
        tt = np.arange(traj_hp.shape[0]) / fps
        nshow = min(len(tt), int(fps * 4 / max(sm["cbf_hz"], 1)) + 1)  # ~4 beats
        for j in pick:
            a.plot(tt[:nshow], traj_hp[:nshow, j], lw=1)
        a.set_xlabel("Time (s)")
        a.set_ylabel("Displacement along stroke (µm)")
    else:
        a.text(0.5, 0.5, "no beating points tracked", ha="center", va="center", transform=a.transAxes)
    a.set_title("Tracked points (largest-amplitude examples)")

    a = ax[1, 2]
    if len(amp_pts):
        a.hist(amp_pts, bins=30, color="#1c7ed6", alpha=0.85)
        a.axvline(sm["amplitude_p90_um"], color="#e8590c", ls="--", lw=1, label="90th percentile")
        a.legend(frameon=False)
    a.set_xlabel("Peak-to-peak amplitude per point (µm)")
    a.set_ylabel("Tracked points")
    a.set_title("Amplitude distribution")

    for a in ax.ravel():
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "overview.png", dpi=130)
    plt.close(fig)


# =============================================================================
# Master CSV (one row per video, replaces older rows for the same video)
# =============================================================================
MASTER_FIELDS = [
    "video", "subject_id", "label", "status", "cbf_hz", "cbf_source", "cbf_iqr_hz",
    "cbf_spectrum_peak_hz", "spectral_regularity", "motile_fraction",
    "amplitude_p90_um", "amplitude_median_um", "amplitude_vel_p90_um",
    "peak_velocity_p90_um_s", "peak_velocity_median_um_s", "stroke_velocity_um_s", "mean_speed_um_s",
    "noise_speed_um_s", "n_tracked_points", "n_frames", "n_outlier_frames",
    "roi_x", "roi_y", "roi_w", "roi_h", "true_fps", "um_per_px", "analysed_at",
]


def update_master_csv(master: Path, summary: dict) -> None:
    rows = []
    if master.exists():
        with open(master, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("video") != summary["video"]]
    rows.append({k: summary.get(k, "") for k in MASTER_FIELDS})
    master.parent.mkdir(parents=True, exist_ok=True)
    with open(master, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=MASTER_FIELDS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


# =============================================================================
# CLI
# =============================================================================
def resolve(p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (PROJECT_DIR / path)


def parse_args(argv):
    ap = argparse.ArgumentParser(description="Cilia beat frequency, amplitude and velocity from HSVM video.")
    ap.add_argument("--video", help="video file, TIFF stack, or folder of videos")
    ap.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"), help="ROI in pixels")
    ap.add_argument("--select-roi", action="store_true", help="draw the ROI with the mouse")
    ap.add_argument("--fps", type=float, help="true acquisition frame rate")
    ap.add_argument("--um-per-px", type=float, help="calibration in µm per pixel")
    ap.add_argument("--cbf", type=float, help="force CBF (Hz) instead of measuring it")
    ap.add_argument("--label", help="class label for ML, e.g. PCD or control")
    ap.add_argument("--subject-id", help="patient / donor id")
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--winsize", type=int, help="Farneback window size (px)")
    ap.add_argument("--flow", choices=["dis", "farneback"], help="optical flow method (default dis)")
    ap.add_argument("--clahe", action="store_true", help="contrast enhancement for faint videos")
    ap.add_argument("--out", default="results", help="output folder (default: results/)")
    ap.add_argument("--no-plots", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    a = parse_args(argv)
    cfg = dict(CONFIG)
    if a.video:  # CLI mode: CONFIG ROI is not reused for other videos
        cfg["roi"] = None
    for key, val in (("video", a.video), ("roi", tuple(a.roi) if a.roi else None),
                     ("true_fps", a.fps), ("um_per_px", a.um_per_px), ("label", a.label),
                     ("subject_id", a.subject_id), ("cbf_override", a.cbf)):
        if val is not None:
            cfg[key] = val
    if a.select_roi:
        cfg["select_roi"] = True

    s = Settings(true_fps=float(cfg["true_fps"]), um_per_px=float(cfg["um_per_px"]),
                 start_frame=a.start_frame, max_frames=a.max_frames,
                 use_clahe=a.clahe, cbf_override=cfg["cbf_override"], save_plots=not a.no_plots)
    if a.winsize:
        s.winsize = a.winsize
    if a.flow:
        s.flow_method = a.flow

    src = resolve(cfg["video"])
    if src.is_dir():
        videos = sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    elif src.exists():
        videos = [src]
    else:
        raise SystemExit(f"Video not found: {src}\nPut videos in {PROJECT_DIR / 'videos'} or pass --video PATH")
    if not videos:
        raise SystemExit(f"No videos found in {src}")

    out_root = resolve(a.out)
    master = out_root / "master_features.csv"
    saved_rois = load_roi_file()

    for vp in videos:
        print(f"\n=== {vp.name} ===")
        cf = container_fps(vp)
        if cf and abs(cf - s.true_fps) > 1:
            print(f"  note: file says {cf:g} fps, using true fps = {s.true_fps:g}")

        if cfg["select_roi"]:
            roi = select_roi_interactive(vp, s)
            save_roi(vp, roi)
        elif cfg["roi"] and len(videos) == 1:
            roi = tuple(cfg["roi"])
        elif vp.name in saved_rois:
            roi = saved_rois[vp.name]
        else:
            print("  no ROI given or saved in rois.csv -> opening ROI picker")
            roi = select_roi_interactive(vp, s)
            save_roi(vp, roi)

        try:
            sm = analyse_video(vp, roi, s, out_root / vp.stem,
                               label=cfg["label"] or "", subject_id=cfg["subject_id"] or "")
        except (ValueError, IOError) as e:
            print(f"  SKIPPED: {e}")
            continue
        update_master_csv(master, sm)

        print(f"  status:              {sm['status']}  (motile area {100 * sm['motile_fraction']:.0f}%)")
        print(f"  CBF:                 {sm['cbf_hz']:.2f} Hz ({sm['cbf_source']}), IQR {sm['cbf_iqr_hz']:.2f} Hz")
        print(f"  amplitude (p90):     {sm['amplitude_p90_um']:.2f} µm   median {sm['amplitude_median_um']:.2f} µm"
              f"   [velocity-spectrum check {sm['amplitude_vel_p90_um']:.2f} µm]")
        print(f"  stroke velocity:     {sm['stroke_velocity_um_s']:.1f} µm/s  (2 x amplitude x CBF)")
        print(f"  peak velocity (p90): {sm['peak_velocity_p90_um_s']:.1f} µm/s   "
              f"mean speed {sm['mean_speed_um_s']:.1f} µm/s   noise floor {sm['noise_speed_um_s'] or 'n/a'} µm/s")
        print(f"  beat regularity:     {sm['spectral_regularity']:.3f}")
        print(f"  outlier frames:      {sm['n_outlier_frames']} of {sm['n_frames'] - 1}")
        print(f"  -> {out_root / vp.stem}")
    print(f"\nMaster feature table: {master}")


if __name__ == "__main__":
    main()
