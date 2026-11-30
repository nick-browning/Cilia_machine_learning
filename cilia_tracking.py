"""
Cilia tracking: follow beating cilia through high-speed video microscopy (HSVM).

This is step 1 of the cilia machine-learning project: an automated, validated
record of how the cilia move. Later steps (beat frequency, amplitude, PCD vs
control features) build on the trajectories written here.

Workflow for each video
-----------------------
1. CROP (interactive, always asked first): a window shows the video's first frame
   with an optional motion heat-map; you drag a box around the cilia and confirm it
   on a zoomed, looping preview. Zoomed-out recordings need this. Crops are saved to
   crops.csv and pre-drawn next time. With a folder of videos, all crops are asked
   for up front, then tracking runs unattended.
2. DETECT: inside the crop, cilia = pixels whose intensity changes above noise AND that
   really move (optical-flow speed), which keeps the shimmering cell body out. Tracking
   points are seeded on cilium centrelines found with a line (ridge) detector.
3. TRACK: every point is followed through every frame (see "Method" below).
4. SAVE: results/<video>/ gets trajectories (tracks.npz + tracks.csv), per-point
   summaries (points.csv), an overlay video with motion trails
   (tracking_overlay.mp4), an overview figure and summary.json.
5. REVIEW: for a single video a review window then plays the footage with every
   tracked point drawn on it (pause, step frame by frame, hide points, follow one
   point). Reopen any time with --review. See review_tool.py.

Run
---
    .venv/bin/python cilia_tracking.py --video videos/X.mp4           # asks for crop, then tracks
    .venv/bin/python cilia_tracking.py --video videos/                # every video in the folder
    .venv/bin/python cilia_tracking.py --video videos/X.mp4 --reuse-crop   # saved crop, no window
    .venv/bin/python cilia_tracking.py --video videos/X.mp4 --crop X Y W H # scripted, no window
    .venv/bin/python cilia_tracking.py --video videos/X.mp4 --review       # look at existing results
    .venv/bin/python cilia_tracking.py --video videos/X.mp4 --manual-selection   # click the points
                                                    # yourself; tracked with DIS optical flow
    .venv/bin/python cilia_tracking.py --video videos/X.mp4 --manual-selection --manual-method farneback
                                                    # ...or with Farneback flow, as in the Colab script
    .venv/bin/python cilia_tracking.py --video videos/X.mp4 --manual-selection --manual-method frame-by-frame
                                                    # ...or mark every cilium on every frame yourself
                                                    #   (no tracker: the reference to compare against)
Or edit CONFIG below and press Run in VS Code.

Method (why it is accurate)
---------------------------
Chaining optical flow frame to frame (t -> t+1 -> t+2 ...) lets small errors add
up: on synthetic cilia the points drifted 3-6 µm off the cilia within 2 s. Here
each frame is instead tracked from the most similar earlier frame that is within a
couple of pixels of motion. Beating is close to periodic, so that is usually a frame
one or more beats earlier, and every frame is only ~10 tracking steps from frame 0
however long the video is. Similarity is judged per 32 px tile, so tiles that beat
out of step with each other each find their own references. Each step uses DIS
optical flow both forwards and backwards; the two are averaged (halves the noise)
and their disagreement (forward-backward error) flags unreliable positions. After each
step the point is snapped sideways (<= 0.75 px) onto the nearest cilium centreline, so it
stays on a visible cilium instead of drifting with the smoothed flow.
Validated against synthetic videos with known cilium positions:
tests/validate_tracking.py (see CLAUDE.md for current numbers).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import crop_tool

PROJECT_DIR = Path(__file__).resolve().parent

# =============================================================================
# CONFIG: used when the script runs with no command-line arguments (VS Code Run).
# =============================================================================
CONFIG = dict(
    video="videos/",          # a video file or a folder of videos (relative to this folder)
    crop=None,                # (x, y, w, h) to skip the crop window, None = ask
    reuse_crop=False,         # True = use the crop saved in crops.csv without asking
    method="track",           # "track" (follow points), "freQ" (beat-frequency map, no tracking,
                              #   FreQ-style: see freq_map.py) or "both"
    true_fps=500.0,           # real acquisition frame rate (the file's fps tag is usually wrong)
    um_per_px=0.20,           # spatial calibration, µm per pixel
    manual_selection=False,   # True = click the points to track yourself (after cropping)
    manual_method="dis",      # tracker for clicked points: "dis" (DIS optical flow with reference
                              #   frames, snapping onto cilia and drift correction), "farneback"
                              #   (Farneback flow frame to frame, as in the old Colab script) or
                              #   "frame-by-frame" (you click every cilium on every frame; no tracker)
)


@dataclass
class Settings:
    true_fps: float = 500.0             # real acquisition frame rate (Hz)
    um_per_px: float = 0.20             # spatial calibration

    # frame range
    start_frame: int = 0
    max_frames: int | None = None       # None = whole video

    # preprocessing
    pre_blur_sigma: float = 1.0         # Gaussian blur (px) against sensor noise before flow
    normalize_brightness: bool = True   # remove frame-to-frame illumination flicker
    use_clahe: bool = False             # local contrast boost for faint videos
    remove_static: bool = False         # track on (frame - per-pixel temporal median). Tested: it
                                        #   made tracking worse on realistic synthetic video

    # cilia detection (where to put tracking points)
    seed_where: str = "moving"          # "moving" = only pixels that move; "all" = whole crop
    activity_noise_mult: float = 4.0    # a pixel "moves" if its temporal std > this x noise std...
    activity_rel_min: float = 0.25      # ...and > this fraction of the crop's 99th-percentile activity
                                        #   (keeps slow cell-body drift out of the cilia mask)
    flow_speed_rel_min: float = 0.3     # ...and its mean optical-flow speed > this fraction of the
                                        #   crop's 95th percentile: cilia sweep, while cell-body
                                        #   texture only shimmers in place (similar intensity change,
                                        #   far less real motion)
    min_region_px: int = 30             # ignore moving specks smaller than this (px)
    texture_noise_mult: float = 3.0     # seeds also need image structure in frame 0 (local contrast
                                        #   > this x noise), so they start ON a cilium rather than in
                                        #   the empty space a cilium sweeps through later
    seed_spacing_px: int = 3            # grid spacing of tracking points

    # cilium centrelines (ridges): points are seeded on them and snapped back onto them after
    # every tracking step, so they stay on visible cilia instead of drifting with smoothed flow
    snap_to_ridges: bool = True
    ridge_sigma_px: float = 1.5         # scale of the line detector (~ apparent cilium half-width)
    ridge_polarity: str = "auto"        # "dark", "bright" or "auto" (stronger mean ridge response)
    ridge_rel_min: float = 0.3          # seeds: ridge stronger than this x its 99th percentile
    snap_rel_min: float = 0.15          # snapping: weaker ridges accepted (cilia fade in/out of focus)
    snap_radius_px: float = 0.75        # how far sideways a point may be moved onto a ridge (larger
                                        #   radii jump to neighbouring cilia)

    # optical flow (OpenCV DIS)
    dis_patch_size: int = 16            # px; on realistic (blurry, faint) cilia 16 gave the lowest
                                        #   per-step error (8: 0.90, 12: 0.76, 16: 0.67 x the motion)
    dis_patch_stride: int = 4

    # reference frames: "tree" = track each frame from the most similar earlier frame (see module
    # docstring); "chain" = plain frame-to-frame (t-1 -> t), best combined with ridge snapping
    reference_mode: str = "tree"
    tile_px: int = 32                   # region size that chooses its own reference frames
    tile_margin_px: int = 16            # context around a tile; must exceed how far tips swing
    similarity_blur_px: float = 3.0     # blur before comparing frames (keeps the comparison
                                        #   proportional to motion for shifts of several px)
    max_hop_px: float = 2.0             # only track between frames this similar (approx. px of motion)
    hop_cost: float = 0.5               # extra cost of a hop at max_hop_px vs a near-identical one

    # quality control: a position is "reliable" when every step on its chain back to frame 0
    # passed both checks (on synthetic data reliable positions have ~2-3x smaller errors)
    max_fb_error_px: float = 2.0        # forward-backward flow disagreement (px)
    photometric_mult: float = 3.0       # patch-appearance change between a frame and its reference,
                                        #   relative to the video's median step change

    # drift correction: cilia are anchored at their base, so over several beats a point on a
    # cilium has no net movement. Motion slower than anchor_cutoff_frac x the beat frequency
    # (estimated from the raw intensity spectrum, independent of tracking) is removed.
    anchor_drift: bool = True
    anchor_cutoff_frac: float = 0.25
    beat_min_hz: float = 2.0            # search range for the beat-frequency estimate
    beat_max_hz: float = 45.0

    # manual selection (--manual-selection): clicked points tracked like the original Colab
    # script, i.e. Farneback dense optical flow between consecutive raw greyscale frames,
    # with the same parameters, sampled at each point and accumulated frame by frame
    farneback_pyr_scale: float = 0.5    # image pyramid scale (0.5 = classical)
    farneback_levels: int = 3           # number of pyramid levels
    farneback_winsize: int = 15         # averaging window (px): larger = smoother, less detail
    farneback_iterations: int = 3       # iterations per pyramid level
    farneback_poly_n: int = 5           # neighbourhood for the polynomial expansion
    farneback_poly_sigma: float = 1.2   # Gaussian sigma for the polynomial expansion
    manual_outlier_sd: float = 3.0      # Colab outlier filter: frames whose peak point motion is
                                        #   above mean + this x SD are flagged (debris / mucus)
    manual_method: str = "dis"          # "dis": DIS optical flow from reference frames, snapping
                                        #   onto cilium centrelines, drift correction (the automatic
                                        #   pipeline's tracker) run on the clicked points.
                                        #   "farneback": Farneback flow frame to frame, as in the
                                        #   Colab script. On synthetic cilia with perfect clicks
                                        #   "farneback" drifted 1-6 µm over 300 frames.
                                        #   "frame-by-frame": no tracker; you mark every cilium on
                                        #   every frame (Chioccioli et al. 2019), the reference
    # frame-by-frame (--manual-method frame-by-frame): each frame's clicks along a cilium are fitted
    # with x(s), y(s) polynomials in distance along the clicks (Chioccioli et al. 2019, bioRxiv 614966)
    fbf_poly_degree: int = 4            # polynomial degree, as in the paper (lower if fewer clicks)
    fbf_points_per_cilium: int = 7      # output points per cilium, evenly spaced in arc length from
                                        #   base to tip (the paper's users clicked about 7)
    fbf_max_gap_frames: int = 10        # unmarked runs up to this long are filled by linear
                                        #   interpolation (flagged unreliable); longer gaps stay empty

    # beat-frequency map (--method freQ, freq_map.py): FreQ-style per-pixel intensity spectra,
    # no tracking. Uses beat_min_hz / beat_max_hz as the frequency band
    freq_blur_sigma: float = 1.0        # Gaussian blur (px) before the spectra (noise vs. detail)
    freq_window_s: float = 1.0          # Welch segment length (s); shorter clips use one segment
                                        #   of the whole clip. Resolution = 1 / window
    freq_grid_hz: float = 0.05          # frequency grid after zero padding (peak placement only;
                                        #   does not improve the true resolution)
    freq_min_cycles: float = 3.0        # frequencies with fewer cycles than this in the window are
                                        #   ignored (a 0.6 s clip cannot measure below 5 Hz)
    freq_snr_min: float = 10.0          # a pixel is beating if its spectral peak is >= this x
                                        #   the median power in the band
    freq_require_moving: bool = True    # ...and it lies in the moving mask (flow-speed test keeps
                                        #   cell-body shimmer out)
    freq_min_region_px: int = 10        # beating patches smaller than this are dropped (noise)
    freq_subharmonic_ratio: float = 0.3 # take f/2 when its peak has >= this x the power of the
                                        #   peak at f (a cilium crossing a pixel twice per beat
                                        #   makes it flicker at 2 x CBF)
    freq_local_ref_sigma_px: float = 6.0  # a pixel at 2-4 x its neighbourhood's CBF (power-averaged
                                        #   spectrum of beating pixels within ~this radius) is a
                                        #   harmonic and is divided down; 0 = off (pure FreQ)
    freq_coherence_sigma_px: float = 3.0  # neighbourhood for the local phase-coherence map
    freq_time_window_s: float = 0.25    # window for CBF over time (at least 3 beats)

    # output
    save_csv: bool = True               # tracks.csv (long format; large for long videos)
    save_video: bool = True             # tracking_overlay.mp4
    save_plots: bool = True             # tracking_overview.png
    overlay_tail_frames: int = 15       # length of motion trails in the overlay video
    overlay_fps: float = 30.0           # playback rate of the overlay (500 fps -> ~17x slow motion)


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


def open_mp4_writer(path: Path, fps: float, size_wh: tuple[int, int]) -> cv2.VideoWriter:
    """H.264 colour MP4 (plays in QuickTime / VS Code / browsers); mp4v as a fallback."""
    for fourcc in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size_wh, isColor=True)
        if vw.isOpened():
            return vw
    raise RuntimeError(f"OpenCV could not open an MP4 writer for {path}")


# =============================================================================
# Saved crops
# =============================================================================
CROP_FILE = PROJECT_DIR / "crops.csv"


def load_crops() -> dict[str, tuple[int, int, int, int]]:
    crops = {}
    if CROP_FILE.exists():
        with open(CROP_FILE, newline="") as f:
            for row in csv.DictReader(f):
                crops[row["video"]] = tuple(int(row[k]) for k in ("x", "y", "w", "h"))
    return crops


def save_crop(video: Path, crop: tuple[int, int, int, int]) -> None:
    crops = load_crops()
    crops[video.name] = tuple(int(v) for v in crop)
    with open(CROP_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "x", "y", "w", "h"])
        for name, r in sorted(crops.items()):
            w.writerow([name, *r])


# =============================================================================
# Loading + preprocessing the cropped video
# =============================================================================
def load_cropped(path: Path, crop, s: Settings):
    """Read the video, keeping the crop plus a margin of context for the optical flow.
    Returns raw cropped frames (T, h, w) uint8, the first full frame, and the
    (x, y) offset of the padded crop in the full frame."""
    x, y, w, h = crop
    pad = s.tile_margin_px
    out, first = [], None
    for g in iter_frames(path, s.start_frame, s.max_frames):
        if first is None:
            first = g.copy()
            H, W = g.shape
            if x < 0 or y < 0 or x + w > W or y + h > H:
                raise ValueError(f"crop {crop} lies outside the {W}x{H} frame")
            px0, py0 = max(0, x - pad), max(0, y - pad)
            px1, py1 = min(W, x + w + pad), min(H, y + h + pad)
        out.append(g[py0:py1, px0:px1].copy())
    if first is None:
        raise IOError("no frames could be read")
    return np.array(out), first, (px0, py0)


def preprocess(raw: np.ndarray, s: Settings) -> np.ndarray:
    """Flicker removal, static-background removal, optional CLAHE and light blur.
    Returns uint8 (T, h, w)."""
    f = raw.astype(np.float32)
    if s.normalize_brightness:
        m = f.reshape(len(f), -1).mean(axis=1)
        f *= (m.mean() / np.maximum(m, 1e-3))[:, None, None]
    if s.remove_static:
        med = np.empty(f.shape[1:], np.float32)
        for r in range(0, f.shape[1], 16):                  # row chunks keep memory modest
            med[r:r + 16] = np.median(f[:, r:r + 16], axis=0)
        f -= med
        spread = float(np.percentile(np.abs(f), 99.5))
        f = 128 + f * min(4.0, 100.0 / max(spread, 1e-3))  # use the 8-bit range for the flow
    f = np.clip(f, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if s.use_clahe else None
    out = np.empty_like(f)
    for i, g in enumerate(f):
        if clahe is not None:
            g = clahe.apply(g)
        out[i] = cv2.GaussianBlur(g, (0, 0), s.pre_blur_sigma) if s.pre_blur_sigma > 0 else g
    return out


# =============================================================================
# Cilia detection + seeding
# =============================================================================
def flow_speed_map(frames: np.ndarray, region, s: Settings, max_pairs: int = 150) -> np.ndarray:
    """Mean optical-flow speed (px/frame) per pixel of region, from consecutive frame pairs
    spread over the video."""
    x, y, w, h = region
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setPatchSize(s.dis_patch_size)
    dis.setPatchStride(s.dis_patch_stride)
    ts = np.unique(np.linspace(0, len(frames) - 2, min(max_pairs, len(frames) - 1)).astype(int))
    acc = np.zeros((h, w), np.float32)
    for t in ts:
        f = dis.calc(frames[t], frames[t + 1], None)[y:y + h, x:x + w]
        acc += np.sqrt((f ** 2).sum(axis=2))
    return acc / len(ts)


def detect_moving(frames: np.ndarray, region: tuple[int, int, int, int], s: Settings):
    """Motion activity map and mask of moving (beating) pixels inside region (x, y, w, h)
    of the padded frames. Noise level comes from the second temporal difference, which
    smooth cilia motion at HSVM frame rates barely contributes to."""
    x, y, w, h = region
    sub = frames[:, y:y + h, x:x + w].astype(np.float32)
    activity = sub.std(axis=0)
    d2 = sub[2:] - 2 * sub[1:-1] + sub[:-2]
    mad = np.median(np.abs(d2 - np.median(d2, axis=0)), axis=0) / 0.6745
    noise = float(np.median(mad) / math.sqrt(6))
    thr = max(s.activity_noise_mult * max(noise, 0.05),
              s.activity_rel_min * float(np.percentile(activity, 99)))
    mask = activity > thr
    if s.flow_speed_rel_min > 0 and len(frames) > 2:
        speed = flow_speed_map(frames, region, s)
        mask &= speed > s.flow_speed_rel_min * float(np.percentile(speed, 95))
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=2)
    lab, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
        mask = np.isin(lab, 1 + np.flatnonzero(sizes >= s.min_region_px))
    return activity, mask, noise


def local_contrast(img: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Local RMS contrast after removing the slowly varying background."""
    f = img.astype(np.float32)
    hp = f - cv2.GaussianBlur(f, (0, 0), sigma)
    return np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), sigma))


def beat_frequency(frames: np.ndarray, region, mask: np.ndarray, s: Settings) -> float | None:
    """Dominant temporal frequency of intensity changes over the moving pixels (Hz).
    May be the beat frequency or its 2nd harmonic; only used to set the drift filter."""
    if not mask.any() or len(frames) < 64:
        return None
    from scipy import signal
    x, y, w, h = region
    v = frames[:, y:y + h, x:x + w].astype(np.float32)[:, mask]
    nper = int(min(len(v), 2 ** int(math.log2(max(64, s.true_fps)))))
    f, P = signal.welch(v - v.mean(axis=0), fs=s.true_fps, nperseg=nper, axis=0, detrend="linear")
    band = (f >= s.beat_min_hz) & (f <= s.beat_max_hz)
    return float(f[band][np.argmax(P[band].mean(axis=1))]) if band.any() else None


def anchor(traj: np.ndarray, beat_hz: float | None, s: Settings) -> np.ndarray:
    """Remove slow drift (below anchor_cutoff_frac x beat frequency), keeping each point's
    mean position."""
    if beat_hz is None or len(traj) < 30 or traj.shape[1] == 0:
        return traj.copy()
    from scipy import signal
    fc = max(0.5, s.anchor_cutoff_frac * beat_hz)
    sos = signal.butter(2, fc, btype="low", fs=s.true_fps, output="sos")
    return traj - signal.sosfiltfilt(sos, traj, axis=0) + traj.mean(axis=0)


def seed_points(mask: np.ndarray, spacing: int) -> np.ndarray:
    """Grid points (x, y) inside the mask, in mask coordinates."""
    gy, gx = np.mgrid[spacing // 2:mask.shape[0]:spacing, spacing // 2:mask.shape[1]:spacing]
    keep = mask[gy, gx]
    return np.stack([gx[keep], gy[keep]], axis=1).astype(np.float64)


# =============================================================================
# Tracking
# =============================================================================
_PATCH = np.array([(dx, dy) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)], np.float32)


def _remap(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear sampling of img (float32, one or two channels) at points xy (..., 2)."""
    shp = xy.shape[:-1]
    mx = np.ascontiguousarray(xy[..., 0].reshape(-1, 1), dtype=np.float32)
    my = np.ascontiguousarray(xy[..., 1].reshape(-1, 1), dtype=np.float32)
    v = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return v.reshape(*shp, *img.shape[2:])


def _patches(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """5x5 bilinear-sampled intensity patches around each point -> (N, 25)."""
    return _remap(img, pts[:, None, :].astype(np.float32) + _PATCH[None])


def _sample(flow: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Flow vectors (N, 2) at sub-pixel points (N, 2)."""
    return _remap(flow, pts).astype(np.float64)


def ridge_map(img: np.ndarray, sigma: float, polarity: str):
    """Line (cilium centreline) strength and the direction across the line.
    Returns R (h, w) and the doubled-angle map (h, w, 2) = (cos 2a, sin 2a) of the
    across-line direction a (doubled so it can be interpolated without wrap-around)."""
    f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
    dxx = cv2.Sobel(f, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(f, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(f, cv2.CV_32F, 1, 1, ksize=3)
    tmp = np.sqrt(((dxx - dyy) / 2) ** 2 + dxy ** 2)
    a1 = 0.5 * np.arctan2(2 * dxy, dxx - dyy)            # eigenvector of the largest eigenvalue
    if polarity == "dark":                                # dark line: strong positive curvature across
        R = np.maximum((dxx + dyy) / 2 + tmp, 0)
        a = a1
    else:                                                 # bright line: strong negative curvature across
        R = np.maximum(-((dxx + dyy) / 2 - tmp), 0)
        a = a1 + np.pi / 2
    return R, np.dstack([np.cos(2 * a), np.sin(2 * a)]).astype(np.float32)


def snap_to_ridge(R: np.ndarray, ang2: np.ndarray, pts: np.ndarray, radius: float, thr: float):
    """Move each point sideways (across the local line direction) onto the strongest ridge
    within radius px. Returns new points and a flag for points that found a ridge."""
    if len(pts) == 0:
        return pts, np.zeros(0, bool)
    c = _remap(ang2, pts)
    a = 0.5 * np.arctan2(c[:, 1], c[:, 0])
    n = np.stack([np.cos(a), np.sin(a)], axis=1)
    offs = np.arange(-radius, radius + 1e-6, 0.25)
    q = pts[:, None, :] + offs[None, :, None] * n[:, None, :]
    vals = _remap(R, q)
    score = vals * (1 - 0.3 * (offs / max(radius, 1e-6)) ** 2)   # prefer the nearer ridge
    i = np.argmax(score, axis=1)
    best = vals[np.arange(len(pts)), i]
    ok = best >= thr
    out = np.where(ok[:, None], q[np.arange(len(pts)), i], pts)
    return out, ok


def choose_polarity(frames: np.ndarray, region, mask: np.ndarray, s: Settings) -> str:
    """Cilia show as dark or bright lines depending on focus/optics: pick the polarity with the
    stronger mean ridge response inside the moving area (on synthetic data this picked the
    cilia, not the gaps between them, in every case; temporal variability did not)."""
    if s.ridge_polarity in ("dark", "bright"):
        return s.ridge_polarity
    x, y, w, h = region
    idx = np.linspace(0, len(frames) - 1, min(24, len(frames))).astype(int)
    score = {}
    for pol in ("dark", "bright"):
        Rs = np.array([ridge_map(frames[i], s.ridge_sigma_px, pol)[0][y:y + h, x:x + w] for i in idx])
        score[pol] = float(Rs[:, mask].mean()) if mask.any() else 0.0
    return max(score, key=score.get)


def ridge_threshold(frames, region, mask, s: Settings, polarity: str) -> float:
    x, y, w, h = region
    idx = np.linspace(0, len(frames) - 1, min(24, len(frames))).astype(int)
    vals = np.concatenate([ridge_map(frames[i], s.ridge_sigma_px, polarity)[0][y:y + h, x:x + w][mask]
                           for i in idx]) if mask.any() else np.zeros(1)
    return s.ridge_rel_min * float(np.percentile(vals, 99))


def seed_on_ridges(frame0: np.ndarray, region, mask: np.ndarray, s: Settings, polarity: str,
                   thr: float) -> np.ndarray:
    """Seeds on cilium centrelines in frame 0 (inside mask): ridge pixels that are a local
    maximum across the line, thinned to at most one per spacing x spacing cell and refined
    to sub-pixel by snapping. Returns (x, y) in padded-frame coordinates."""
    x, y, w, h = region
    R, ang2 = ridge_map(frame0, s.ridge_sigma_px, polarity)
    gy, gx = np.mgrid[y:y + h, x:x + w]
    cand = mask & (R[y:y + h, x:x + w] >= thr)
    if not cand.any():
        return np.zeros((0, 2))
    pts = np.stack([gx[cand], gy[cand]], axis=1).astype(np.float64)
    r = R[y:y + h, x:x + w][cand]
    c = ang2[y:y + h, x:x + w][cand]
    a = 0.5 * np.arctan2(c[:, 1], c[:, 0])
    n = np.stack([np.cos(a), np.sin(a)], axis=1)
    nms = (r >= _remap(R, pts + n)) & (r >= _remap(R, pts - n))   # centre of the line
    pts, r = pts[nms], r[nms]
    sp = s.seed_spacing_px
    cell = ((pts[:, 1] - y) // sp) * (w // sp + 1) + (pts[:, 0] - x) // sp
    order = np.lexsort((-r, cell))                                  # strongest first per cell
    first = np.r_[True, cell[order][1:] != cell[order][:-1]]
    pts = pts[order][first]
    pts, _ = snap_to_ridge(R, ang2, pts, 1.0, thr)
    return pts


def reference_tree(win_blur: np.ndarray, s: Settings, root: int = 0):
    """For one tile: pick, for every frame, the parent frame it is tracked from.
    Frames are compared after heavy blur; the RMS difference divided by the RMS image
    gradient approximates the motion (px) between them. Edges join frames within
    max_hop_px of motion (plus every pair of consecutive frames, so all frames are
    reachable); a shortest-path tree from frame 0 then gives each frame a short,
    reliable chain of steps back to frame 0."""
    T = len(win_blur)
    # typical image gradient, from a sample of frames (not the mean frame, which is nearly flat
    # once the static background has been removed)
    gs = [np.gradient(win_blur[i]) for i in np.linspace(0, T - 1, min(T, 20)).astype(int)]
    grad = math.sqrt(float(np.mean([(gx ** 2 + gy ** 2).mean() for gy, gx in gs])) / 2) + 1e-6
    X = win_blur[:, ::2, ::2].reshape(T, -1).astype(np.float32)
    X -= X.mean(axis=1, keepdims=True)
    sq = (X * X).sum(axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * (X @ X.T), 0) / X.shape[1]
    noise2 = np.percentile(np.diag(D2, 1), 5)
    disp = np.sqrt(np.maximum(D2 - noise2, 0)) / grad          # approx. px of motion
    adj = disp <= s.max_hop_px
    i = np.arange(T - 1)
    adj[i, i + 1] = adj[i + 1, i] = True
    np.fill_diagonal(adj, False)
    weights = np.where(adj, 1 + s.hop_cost * (disp / s.max_hop_px) ** 2, 0).astype(np.float64)
    dist, parent = dijkstra(csr_matrix(weights), directed=False, indices=root, return_predecessors=True)
    order = np.argsort(dist, kind="stable")
    depth = np.zeros(T, int)
    for v in order[1:]:
        depth[v] = depth[parent[v]] + 1
    return parent, order, depth


def track(frames: np.ndarray, seeds: np.ndarray, s: Settings, progress=True,
          polarity: str | None = None, ridge_thr: float = 0.0, root: int = 0):
    """Track seeds (x, y in padded-frame coordinates, defined in frame 0) through all frames.
    Returns traj (T, N, 2), valid (T, N) and a quality dict. Each step u -> v records the
    forward-backward flow error and the photometric residual (mean |change| of the 5x5
    patch around the point). With polarity given, each step's position is then snapped onto
    the nearest cilium centreline. A position is valid when the worst values along its whole
    chain of steps back to frame 0 pass the thresholds in Settings and (when snapping) the
    point sits on a centreline in that frame."""
    T, Hc, Wc = frames.shape
    N = len(seeds)
    traj = np.full((T, N, 2), np.nan)
    step_fb = np.zeros((T, N))
    chain_fb = np.zeros((T, N))
    step_ph = np.zeros((T, N))
    chain_ph = np.zeros((T, N))
    on_ridge = np.ones((T, N), bool)
    depth_all = []
    if N == 0:
        return traj, np.zeros((T, 0), bool), dict(step_fb=step_fb, chain_fb=chain_fb,
                                                  chain_photo=chain_ph, step_photo=step_ph,
                                                  on_ridge=on_ridge), dict(tiles=0)
    traj[root] = seeds
    blur = np.array([cv2.GaussianBlur(f.astype(np.float32), (0, 0), s.similarity_blur_px) for f in frames])
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setPatchSize(s.dis_patch_size)
    dis.setPatchStride(s.dis_patch_stride)

    tsz, m = s.tile_px, s.tile_margin_px
    x_lo, y_lo = int(seeds[:, 0].min()), int(seeds[:, 1].min())
    tiles = [(tx, ty) for ty in range(y_lo, int(seeds[:, 1].max()) + 1, tsz)
             for tx in range(x_lo, int(seeds[:, 0].max()) + 1, tsz)]
    t0 = time.time()
    for k, (tx, ty) in enumerate(tiles):
        sel = ((seeds[:, 0] >= tx) & (seeds[:, 0] < tx + tsz) &
               (seeds[:, 1] >= ty) & (seeds[:, 1] < ty + tsz))
        if not sel.any():
            continue
        x0, y0 = max(0, tx - m), max(0, ty - m)
        x1, y1 = min(Wc, tx + tsz + m), min(Hc, ty + tsz + m)
        if s.reference_mode == "chain":
            parent = np.r_[np.arange(1, root + 1), -1, np.arange(root, T - 1)]
            order = np.r_[root, np.arange(root - 1, -1, -1), np.arange(root + 1, T)]
            depth = np.abs(np.arange(T) - root)
        else:
            parent, order, depth = reference_tree(blur[:, y0:y1, x0:x1], s, root)
        depth_all.append(depth)
        win = np.ascontiguousarray(frames[:, y0:y1, x0:x1])
        winf = win.astype(np.float32)
        p = np.empty((T, sel.sum(), 2))
        p[root] = seeds[sel] - [x0, y0]
        fb, cfb, ph, cph = (np.zeros((T, sel.sum())) for _ in range(4))
        ridge_ok = np.ones((T, sel.sum()), bool)
        wh, ww = win.shape[1:]
        for v in order[1:]:
            u = parent[v]
            fwd = _sample(dis.calc(win[u], win[v], None), p[u])
            bwd = _sample(dis.calc(win[v], win[u], None), p[u] + fwd)
            p[v] = p[u] + 0.5 * (fwd - bwd)               # symmetric estimate
            e = np.sqrt(((fwd + bwd) ** 2).sum(axis=1))   # forward-backward disagreement
            if polarity:
                R, ang2 = ridge_map(winf[v], s.ridge_sigma_px, polarity)
                p[v], ok = snap_to_ridge(R, ang2, p[v], s.snap_radius_px, ridge_thr)
                ridge_ok[v] = ok
            outside = ((p[v, :, 0] < 1) | (p[v, :, 0] > ww - 2) |
                       (p[v, :, 1] < 1) | (p[v, :, 1] > wh - 2))
            e[outside] = np.inf
            fb[v] = e
            cfb[v] = np.maximum(cfb[u], e)
            ph[v] = np.abs(_patches(winf[v], p[v]) - _patches(winf[u], p[u])).mean(axis=1)
            cph[v] = np.maximum(cph[u], ph[v])
        traj[:, sel] = p + [x0, y0]
        step_fb[:, sel] = fb
        chain_fb[:, sel] = cfb
        step_ph[:, sel] = ph
        chain_ph[:, sel] = cph
        on_ridge[:, sel] = ridge_ok
        if progress:
            print(f"    tracking: tile {k + 1}/{len(tiles)}  ({time.time() - t0:.0f} s)", end="\r")
    if progress:
        print(" " * 60, end="\r")
    d = np.concatenate(depth_all) if depth_all else np.zeros(1)
    ph_ref = float(np.median(np.delete(step_ph, root, axis=0))) if T > 1 else 0.0
    valid = ((chain_fb <= s.max_fb_error_px) & (chain_ph <= s.photometric_mult * max(ph_ref, 1e-3))
             & on_ridge)
    info = dict(tiles=len(depth_all), chain_depth_median=float(np.median(d)),
                chain_depth_p95=float(np.percentile(d, 95)), chain_depth_max=int(d.max()),
                median_step_photometric_grey=round(ph_ref, 3))
    info["on_ridge_fraction"] = round(float(on_ridge.mean()), 4)
    quality = dict(step_fb=step_fb, chain_fb=chain_fb, chain_photo=chain_ph, step_photo=step_ph,
                   on_ridge=on_ridge)
    return traj, valid, quality, info


# =============================================================================
# Per-point motion summary
# =============================================================================
def point_metrics(traj_um: np.ndarray, valid: np.ndarray, fps: float):
    """Per tracked point: excursion (2nd-98th percentile range along its main axis of
    motion) and speed, using reliable frames only."""
    T, N, _ = traj_um.shape
    exc = np.full(N, np.nan)
    speed_med = np.full(N, np.nan)
    speed_p95 = np.full(N, np.nan)
    axis_deg = np.full(N, np.nan)
    # light temporal smoothing before differentiating (tracking noise is white)
    sm = ndimage.gaussian_filter1d(traj_um, sigma=1.0, axis=0, mode="nearest")
    step = np.sqrt((np.diff(sm, axis=0) ** 2).sum(axis=2)) * fps
    step_ok = valid[1:] & valid[:-1]
    for j in range(N):
        ok = valid[:, j]
        if ok.sum() < 10:
            continue
        xy = traj_um[ok, j] - traj_um[ok, j].mean(axis=0)
        _, _, vt = np.linalg.svd(xy, full_matrices=False)
        proj = xy @ vt[0]
        lo, hi = np.percentile(proj, [2, 98])
        exc[j] = hi - lo
        axis_deg[j] = math.degrees(math.atan2(vt[0, 1], vt[0, 0])) % 180
        sp = step[step_ok[:, j], j]
        if len(sp):
            speed_med[j] = np.median(sp)
            speed_p95[j] = np.percentile(sp, 95)
    return exc, speed_med, speed_p95, axis_deg


# =============================================================================
# Full analysis of one video
# =============================================================================
def analyse_video(path: Path, crop, s: Settings, out_dir: Path, progress=True) -> dict:
    t_start = time.time()
    raw, first, (px0, py0) = load_cropped(path, crop, s)
    T = len(raw)
    if T < 3:
        raise ValueError(f"only {T} frames")
    frames = preprocess(raw, s)
    cx, cy, cw, ch = crop
    region = (cx - px0, cy - py0, cw, ch)              # crop inside the padded frames
    if progress:
        print(f"  {T} frames, crop x={cx} y={cy} {cw}x{ch} px "
              f"({cw * s.um_per_px:.1f} x {ch * s.um_per_px:.1f} µm), {s.true_fps:g} fps")

    activity, moving, noise = detect_moving(frames, region, s)
    x, y, w, h = region
    area = moving if s.seed_where == "moving" else np.ones_like(moving)
    polarity, ridge_thr = None, 0.0
    if s.snap_to_ridges and area.any():
        polarity = choose_polarity(frames, region, area, s)
        ridge_thr = ridge_threshold(frames, region, area, s, polarity)
        seeds = seed_on_ridges(frames[0], region, area, s, polarity, ridge_thr)
        ridge_thr *= s.snap_rel_min / s.ridge_rel_min
    else:
        textured = local_contrast(frames[0])[y:y + h, x:x + w] > s.texture_noise_mult * max(noise, 0.05)
        seeds = seed_points(area & textured, s.seed_spacing_px) + [x, y]   # padded-frame coords
    if progress:
        print(f"  moving area {100 * moving.mean():.0f}% of crop, noise {noise:.2f} grey levels, "
              f"{len(seeds)} tracking points")

    traj_raw, valid, quality, info = track(frames, seeds, s, progress, polarity, ridge_thr)
    info["ridge_polarity"] = polarity
    step_fb, chain_fb = quality["step_fb"], quality["chain_fb"]
    beat_hz = beat_frequency(raw, region, moving, s)
    traj = anchor(traj_raw, beat_hz, s) if s.anchor_drift else traj_raw
    traj_full = traj + [px0, py0]                                 # full-frame pixel coordinates
    traj_um = traj_full * s.um_per_px
    exc, sp_med, sp_p95, axis_deg = point_metrics(traj_um, valid, s.true_fps)

    def q(a, p):
        a = a[np.isfinite(a)]
        return round(float(np.percentile(a, p)), 3) if len(a) else None

    n = len(seeds)
    summary = dict(
        video=path.name,
        status=("moving cilia tracked" if n and s.seed_where == "moving" else
                "all crop points tracked" if n else "no moving cilia detected"),
        crop_x=cx, crop_y=cy, crop_w=cw, crop_h=ch,
        n_frames=int(T), duration_s=round(T / s.true_fps, 4),
        moving_fraction_of_crop=round(float(moving.mean()), 4),
        noise_grey_levels=round(noise, 3),
        n_points=int(n),
        reliable_fraction=round(float(valid.mean()), 4) if n else None,
        points_reliable_all_frames=int(valid.all(axis=0).sum()) if n else 0,
        median_step_fb_error_px=round(float(np.median(step_fb[1:][np.isfinite(step_fb[1:])])), 4) if n else None,
        excursion_median_um=q(exc, 50), excursion_p90_um=q(exc, 90),
        beat_frequency_estimate_hz=round(beat_hz, 2) if beat_hz else None,
        drift_corrected=bool(s.anchor_drift and beat_hz),
        speed_median_um_s=q(sp_med, 50), speed_p95_p90_um_s=q(sp_p95, 90),
        **info,
        true_fps=s.true_fps, um_per_px=s.um_per_px,
        file_fps_tag=container_fps(path),
        runtime_s=round(time.time() - t_start, 1),
        analysed_at=datetime.now().isoformat(timespec="seconds"),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(dict(summary=summary, settings=asdict(s)), f, indent=2)
    np.savez_compressed(
        out_dir / "tracks.npz",
        xy_px=traj_full.astype(np.float32), xy_raw_px=(traj_raw + [px0, py0]).astype(np.float32),
        valid=valid, step_fb_error_px=step_fb.astype(np.float32),
        chain_fb_error_px=chain_fb.astype(np.float32),
        chain_photometric_grey=quality["chain_photo"].astype(np.float32),
        step_photometric_grey=quality["step_photo"].astype(np.float32), on_ridge=quality["on_ridge"],
        frame=np.arange(T) + s.start_frame, time_s=np.arange(T) / s.true_fps,
        seed_px=(seeds + [px0, py0]).astype(np.float32), crop=np.array(crop),
        activity=activity.astype(np.float32), moving_mask=moving,
        fps=s.true_fps, um_per_px=s.um_per_px)
    write_points_csv(out_dir / "points.csv", seeds + [px0, py0], exc, sp_med, sp_p95, axis_deg, valid, s)
    if s.save_csv and n:
        write_tracks_csv(out_dir / "tracks.csv", traj_full, valid, chain_fb, s)
    if s.save_video:
        write_overlay_video(out_dir / "tracking_overlay.mp4", raw, region, traj, valid, s, seeds)
    if s.save_plots:
        save_overview(out_dir / "tracking_overview.png", path.name, first, crop, raw, region,
                      activity, moving, traj, valid, exc, s, summary, seeds)
    return summary


def analyse_freq(path: Path, crop, s: Settings, out_dir: Path, progress=True) -> dict:
    """FreQ-style beat-frequency map of the crop (no tracking): see freq_map.py.
    Writes freq_map.npz, freq_summary.json and freq_overview.png to out_dir."""
    import dataclasses
    import freq_map
    t_start = time.time()
    raw, first, (px0, py0) = load_cropped(path, crop, s)
    T = len(raw)
    if T < 64:
        raise ValueError(f"only {T} frames, too short for spectra (need >= 64)")
    cx, cy, cw, ch = crop
    region = (cx - px0, cy - py0, cw, ch)
    if progress:
        print(f"  {T} frames, crop x={cx} y={cy} {cw}x{ch} px "
              f"({cw * s.um_per_px:.1f} x {ch * s.um_per_px:.1f} µm), {s.true_fps:g} fps")
    moving = None
    if s.freq_require_moving:
        _, moving, _ = detect_moving(preprocess(raw, s), region, s)
    frames = preprocess(raw, dataclasses.replace(s, pre_blur_sigma=s.freq_blur_sigma))
    res = freq_map.analyse(frames, region, moving, s, progress)
    sm = dict(video=path.name, crop_x=cx, crop_y=cy, crop_w=cw, crop_h=ch, **res["summary"],
              moving_fraction_of_crop=round(float(moving.mean()), 4) if moving is not None else None,
              true_fps=s.true_fps, um_per_px=s.um_per_px, file_fps_tag=container_fps(path),
              runtime_s=round(time.time() - t_start, 1),
              analysed_at=datetime.now().isoformat(timespec="seconds"))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "freq_summary.json", "w") as f:
        json.dump(dict(summary=sm, settings=asdict(s)), f, indent=2)
    x, y, w, h = region
    np.savez_compressed(
        out_dir / "freq_map.npz",
        cbf_hz=res["cbf_hz"], snr=res["snr"], power=res["power"], beating=res["beating"],
        subharmonic_used=res["subharmonic_used"], phase=res["phase"], coherence=res["coherence"],
        phasor=res.get("phasor", np.zeros((h, w), np.complex64)),
        moving_mask=moving if moving is not None else np.ones((h, w), bool),
        freqs=res["freqs"], mean_psd=res["mean_psd"], cbf_t_hz=res["cbf_t"], cbf_t_s=res["cbf_t_s"],
        crop=np.array(crop), fps=s.true_fps, um_per_px=s.um_per_px)
    if s.save_plots:
        freq_map.save_overview(out_dir / "freq_overview.png", path.name, first, crop,
                               raw[0, y:y + h, x:x + w], res, s)
    return sm


# =============================================================================
# Outputs
# =============================================================================
# =============================================================================
# Manual selection: clicked points tracked with DIS (default) or Farneback flow
# =============================================================================
def track_manual(frames: np.ndarray, pts0: np.ndarray, start: np.ndarray, s: Settings, progress=True):
    """Track points (padded-frame coordinates) that were placed on frame start[j], forwards and
    backwards through the video, by sampling Farneback flow between consecutive frames at each
    point (bilinear) and adding it up. The reverse flow is also computed: the forward-backward
    disagreement per step flags unreliable positions. Returns traj (T, N, 2), step_fb (T, N)."""
    T, Hc, Wc = frames.shape
    N = len(pts0)
    traj = np.full((T, N, 2), np.nan)
    fb = np.zeros((T, N))
    traj[start, np.arange(N)] = pts0
    prm = dict(pyr_scale=s.farneback_pyr_scale, levels=s.farneback_levels,
               winsize=s.farneback_winsize, iterations=s.farneback_iterations,
               poly_n=s.farneback_poly_n, poly_sigma=s.farneback_poly_sigma, flags=0)

    def step(a, b, active):
        f = cv2.calcOpticalFlowFarneback(frames[a], frames[b], None, **prm)
        r = cv2.calcOpticalFlowFarneback(frames[b], frames[a], None, **prm)
        p = traj[a, active]
        d = _sample(f, p)
        back = _sample(r, p + d)
        traj[b, active] = p + d
        e = np.sqrt(((d + back) ** 2).sum(axis=1))
        q = traj[b, active]
        e[(q[:, 0] < 1) | (q[:, 0] > Wc - 2) | (q[:, 1] < 1) | (q[:, 1] > Hc - 2)] = np.inf
        fb[b, active] = e

    t0 = time.time()
    for t in range(T - 1):                       # forwards from each point's start frame
        active = start <= t
        if active.any():
            step(t, t + 1, active)
        if progress and t % 25 == 0:
            print(f"    tracking: frame {t + 1}/{T}  ({time.time() - t0:.0f} s)", end="\r")
    for t in range(T - 1, 0, -1):                # backwards from each point's start frame
        active = start >= t
        if active.any():
            step(t, t - 1, active)
    if progress:
        print(" " * 60, end="\r")
    return traj, fb


def analyse_manual(path: Path, crop, points: list[dict], s: Settings, out_dir: Path,
                   progress=True) -> dict:
    """Track manually clicked points (full-frame px, with cilium id and clicked frame)."""
    t_start = time.time()
    raw, first, (px0, py0) = load_cropped(path, crop, s)
    T = len(raw)
    if T < 3:
        raise ValueError(f"only {T} frames")
    cil = np.array([p["cilium"] for p in points])
    # renumber cilia 0..n-1 and index points along each cilium in click order (0 = base)
    uniq = sorted(set(cil.tolist()))
    cil = np.array([uniq.index(c) for c in cil])
    order = np.zeros(len(points), int)
    for c in range(len(uniq)):
        idx = np.flatnonzero(cil == c)
        order[idx] = np.arange(len(idx))
    start = np.array([min(max(p["frame"] - s.start_frame, 0), T - 1) for p in points])
    pts0 = np.array([[p["x"] - px0, p["y"] - py0] for p in points], float)
    if progress:
        print(f"  {T} frames, crop x={crop[0]} y={crop[1]} {crop[2]}x{crop[3]} px, "
              f"{len(points)} manual points on {len(uniq)} cilia, "
              + ("DIS optical flow (reference frames, ridge snapping, drift correction)"
                 if s.manual_method == "dis" else "Farneback optical flow frame to frame (Colab settings)"))

    if s.manual_method == "dis":
        traj, step_fb, ok_track, ridge_info = _track_manual_dis(raw, pts0, start, crop, (px0, py0),
                                                                     s, progress)
    else:
        traj, step_fb = track_manual(raw, pts0, start, s, progress)
        ok_track = step_fb <= s.max_fb_error_px
        ridge_info = {}
    traj_full = traj + [px0, py0]
    cal, fps = s.um_per_px, s.true_fps
    # per-frame motion and outlier filter as in the Colab script (peak motion > mean + k SD)
    disp = np.zeros((T, len(points)))
    disp[1:] = np.sqrt((np.diff(traj_full, axis=0) ** 2).sum(axis=2)) * cal      # µm per frame
    peak = disp.max(axis=1)
    thr = peak[1:].mean() + s.manual_outlier_sd * peak[1:].std()
    outlier = peak > thr
    outlier[0] = False
    valid = ok_track & ~outlier[:, None]
    traj_um = traj_full * cal
    exc, sp_med, sp_p95, axis_deg = point_metrics(traj_um, valid, fps)

    # per cilium: base = first clicked point, tip = last clicked point
    cilia_rows = []
    for c in range(len(uniq)):
        idx = np.flatnonzero(cil == c)
        tip, base = idx[np.argmax(order[idx])], idx[np.argmin(order[idx])]
        f_tip = _main_frequency(traj_um[:, tip], valid[:, tip], fps, s)
        cilia_rows.append(dict(
            cilium=c + 1, n_points=len(idx),
            base_excursion_um=_r(exc[base]), tip_excursion_um=_r(exc[tip]),
            tip_speed_median_um_s=_r(sp_med[tip]), tip_speed_p95_um_s=_r(sp_p95[tip]),
            tip_main_frequency_hz=_r(f_tip), tip_reliable_fraction=round(float(valid[:, tip].mean()), 3)))

    summary = dict(
        video=path.name,
        mode=("manual selection, DIS optical flow (reference frames, ridge snapping, drift correction)"
              if s.manual_method == "dis" else "manual selection, Farneback optical flow frame to frame"),
        manual_method=s.manual_method, **ridge_info,
        crop_x=crop[0], crop_y=crop[1], crop_w=crop[2], crop_h=crop[3],
        n_frames=int(T), duration_s=round(T / fps, 4), n_cilia=len(uniq), n_points=len(points),
        reliable_fraction=round(float(valid.mean()), 4),
        n_outlier_frames=int(outlier.sum()), outlier_threshold_um_per_frame=round(float(thr), 4),
        median_step_fb_error_px=round(float(np.median(step_fb[np.isfinite(step_fb)])), 4),
        cilia=cilia_rows, true_fps=fps, um_per_px=cal, file_fps_tag=container_fps(path),
        runtime_s=round(time.time() - t_start, 1),
        analysed_at=datetime.now().isoformat(timespec="seconds"))

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(dict(summary=summary, points=points, settings=asdict(s)), f, indent=2)
    np.savez_compressed(
        out_dir / "tracks.npz", xy_px=traj_full.astype(np.float32), xy_raw_px=traj_full.astype(np.float32),
        valid=valid, step_fb_error_px=step_fb.astype(np.float32), outlier_frames=outlier,
        cilium_id=cil, point_index=order, start_frame_idx=start,
        frame=np.arange(T) + s.start_frame, time_s=np.arange(T) / fps,
        seed_px=traj_full[0].astype(np.float32), crop=np.array(crop), fps=fps, um_per_px=cal)
    with open(out_dir / "cilia.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cilia_rows[0]))
        w.writeheader()
        w.writerows(cilia_rows)
    with open(out_dir / "per_frame.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "mean_motion_um", "p95_motion_um", "peak_motion_um",
                    "mean_speed_um_s", "peak_speed_um_s", "outlier"])
        for t in range(T):
            d = disp[t]
            w.writerow([t + s.start_frame, f"{t / fps:.5f}", f"{d.mean():.4f}",
                        f"{np.percentile(d, 95):.4f}", f"{d.max():.4f}", f"{d.mean() * fps:.2f}",
                        f"{d.max() * fps:.2f}", int(outlier[t])])
    with open(out_dir / "points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point_id", "cilium", "index_from_base", "clicked_frame", "clicked_x_px",
                    "clicked_y_px", "excursion_um", "speed_median_um_s", "speed_p95_um_s",
                    "motion_axis_deg", "reliable_fraction"])
        for j, p in enumerate(points):
            w.writerow([j, cil[j] + 1, order[j], p["frame"], f"{p['x']:.2f}", f"{p['y']:.2f}",
                        *("" if not np.isfinite(v) else f"{v:.3f}"
                          for v in (exc[j], sp_med[j], sp_p95[j], axis_deg[j])),
                        f"{valid[:, j].mean():.3f}"])
    if s.save_csv:
        T_, N_ = valid.shape
        fr = np.repeat(np.arange(T_) + s.start_frame, N_)
        data = np.column_stack([np.tile(np.arange(N_), T_), np.tile(cil + 1, T_), np.tile(order, T_),
                                fr, fr / fps, traj_full.reshape(-1, 2), traj_um.reshape(-1, 2),
                                np.minimum(step_fb.reshape(-1), 99.0), valid.reshape(-1)])
        np.savetxt(out_dir / "tracks.csv", data, delimiter=",",
                   fmt=["%d", "%d", "%d", "%d", "%.5f", "%.3f", "%.3f", "%.4f", "%.4f", "%.3f", "%d"],
                   header="point_id,cilium,index_from_base,frame,time_s,x_px,y_px,x_um,y_um,"
                          "fb_error_px,reliable", comments="")
    region = (crop[0] - px0, crop[1] - py0, crop[2], crop[3])
    if s.save_video:
        write_overlay_video(out_dir / "tracking_overlay.mp4", raw, region, traj, valid, s,
                            traj[0], cilium_id=cil, point_index=order)
    if s.save_plots:
        save_manual_overview(out_dir / "tracking_overview.png", path.name, first, crop, raw, region,
                             traj, valid, cil, order, disp, outlier, s, summary)
    return summary


def _track_manual_dis(raw, pts0, start, crop, offset, s: Settings, progress=True):
    """Clicked points tracked with the pipeline's own tracker: reference-frame tree from the
    frame each group of points was clicked on, DIS flow, snapping onto cilium centrelines and
    drift correction. Returns traj (T, N, 2), step_fb (T, N), valid (T, N), info."""
    px0, py0 = offset
    frames = preprocess(raw, s)
    region = (crop[0] - px0, crop[1] - py0, crop[2], crop[3])
    _, moving, _ = detect_moving(frames, region, s)
    polarity, thr = None, 0.0
    if s.snap_to_ridges and moving.any():
        polarity = choose_polarity(frames, region, moving, s)
        thr = ridge_threshold(frames, region, moving, s, polarity) * s.snap_rel_min / s.ridge_rel_min
    T, N = len(frames), len(pts0)
    traj, fb, ok = np.full((T, N, 2), np.nan), np.zeros((T, N)), np.zeros((T, N), bool)
    for f0 in np.unique(start):
        g = np.flatnonzero(start == f0)
        tr, v, q, _ = track(frames, pts0[g], s, progress, polarity, thr, root=int(f0))
        traj[:, g], fb[:, g], ok[:, g] = tr, q["step_fb"], v
    beat = beat_frequency(raw, region, moving, s)
    if s.anchor_drift:
        traj = anchor(traj, beat, s)
        # keep each point exactly where it was clicked on the frame it was clicked
        traj += (pts0 - traj[start, np.arange(N)])[None]
    return traj, fb, ok, dict(ridge_polarity=polarity, beat_frequency_estimate_hz=_r(beat, 2))


def analyse_frame_by_frame(path: Path, crop, points: list[dict], s: Settings, out_dir: Path,
                           progress=True) -> dict:
    """Frame-by-frame manual tracking (Chioccioli et al. 2019): the user clicked each cilium
    base -> tip on every frame. Each frame's clicks are fitted with x(s), y(s) polynomials and
    resampled at fbf_points_per_cilium points evenly spaced in arc length. Short unmarked gaps
    are interpolated linearly and flagged (valid = False); nothing is tracked."""
    import dataclasses
    import frame_tool

    t_start = time.time()
    groups: dict[tuple[int, int], list] = {}
    for p in points:
        groups.setdefault((int(p["frame"]), int(p["cilium"])), []).append([p["x"], p["y"]])
    fits = {}
    for key, xy in groups.items():
        f = frame_tool.fit_cilium(xy, s.fbf_poly_degree)
        if f is not None:
            fits[key] = f
    if not fits:
        raise ValueError("no frame has a cilium with 2 or more clicked points")
    uniq = sorted({c for _, c in fits})
    f_lo, f_hi = min(f for f, _ in fits), max(f for f, _ in fits)
    sr = dataclasses.replace(s, start_frame=f_lo, max_frames=f_hi - f_lo + 1)
    raw, first, (px0, py0) = load_cropped(path, crop, sr)
    T, C, K = len(raw), len(uniq), s.fbf_points_per_cilium
    if T < f_hi - f_lo + 1:
        raise ValueError(f"marks go to frame {f_hi} but only {f_lo + T - 1} could be read")
    D = s.fbf_poly_degree + 1
    traj = np.full((T, C * K, 2), np.nan)
    marked = np.zeros((T, C), bool)
    n_clicks = np.zeros((T, C), int)
    length_px = np.full((T, C), np.nan)
    poly_x, poly_y = np.full((T, C, D), np.nan), np.full((T, C, D), np.nan)
    for (f, c0), (a, b, L) in fits.items():
        t, c = f - f_lo, uniq.index(c0)
        pts, arc = frame_tool.resample_curve(a, b, L, K)
        traj[t, c * K:(c + 1) * K] = pts
        marked[t, c] = True
        n_clicks[t, c] = len(groups[(f, c0)])
        length_px[t, c] = arc
        poly_x[t, c], poly_y[t, c] = a, b
    # fill short unmarked gaps by linear interpolation in time (the paper interpolated the
    # polynomial coefficients; interpolating the resampled points is the same idea and keeps the
    # points evenly spaced)
    n_interp = np.zeros(C, int)
    tt = np.arange(T)
    for c in range(C):
        m = np.flatnonzero(marked[:, c])
        gap_ok = np.zeros(T, bool)
        for a_, b_ in zip(m[:-1], m[1:]):
            if 1 < b_ - a_ <= s.fbf_max_gap_frames + 1:
                gap_ok[a_ + 1:b_] = True
        n_interp[c] = gap_ok.sum()
        for j in range(c * K, (c + 1) * K):
            for d in range(2):
                traj[gap_ok, j, d] = np.interp(tt[gap_ok], m, traj[m, j, d])
    cil = np.repeat(np.arange(C), K)
    order = np.tile(np.arange(K), C)
    valid = marked[:, cil]                                  # positions that were clicked
    has = np.isfinite(traj[..., 0])                         # clicked or interpolated
    cal, fps = s.um_per_px, s.true_fps
    traj_um = traj * cal
    if progress:
        print(f"  frames {f_lo}-{f_hi} ({T}), crop x={crop[0]} y={crop[1]} {crop[2]}x{crop[3]} px, "
              f"{len(points)} clicks on {int(marked.sum())} cilium-frames, {C} cilia; "
              f"frame-by-frame manual tracking (no optical flow)")

    # motion metrics on every position with a value (interpolated ones included, so that marking
    # every 2nd frame still gives speeds), per cilium over its own frame span
    N = C * K
    exc, sp_med, sp_p95, axis_deg = (np.full(N, np.nan) for _ in range(4))
    cilia_rows = []
    for c in range(C):
        span = np.flatnonzero(has[:, c * K])
        idx = np.arange(c * K, (c + 1) * K)
        if len(span):
            sub = traj_um[span[0]:span[-1] + 1][:, idx]
            ok = np.isfinite(sub[..., 0])
            sub = np.where(ok[..., None], sub, np.nanmean(sub, axis=0))   # longer gaps: mean
            e, m1, m2, ax = point_metrics(sub, ok, fps)
            exc[idx], sp_med[idx], sp_p95[idx], axis_deg[idx] = e, m1, m2, ax
        tip, base = idx[-1], idx[0]
        f_tip = _main_frequency(traj_um[:, tip], has[:, tip], fps, s)
        L = length_px[marked[:, c], c] * cal
        cilia_rows.append(dict(
            cilium=c + 1, frames_marked=int(marked[:, c].sum()), frames_interpolated=int(n_interp[c]),
            first_frame=int(span[0] + f_lo) if len(span) else None,
            last_frame=int(span[-1] + f_lo) if len(span) else None,
            clicks_per_frame_median=_r(np.median(n_clicks[marked[:, c], c]), 1),
            length_median_um=_r(np.median(L)), length_min_um=_r(L.min()), length_max_um=_r(L.max()),
            base_excursion_um=_r(exc[base]), tip_excursion_um=_r(exc[tip]),
            tip_speed_median_um_s=_r(sp_med[tip]), tip_speed_p95_um_s=_r(sp_p95[tip]),
            tip_main_frequency_hz=_r(f_tip), tip_marked_fraction=round(float(marked[:, c].mean()), 3)))

    summary = dict(
        video=path.name, mode="manual frame by frame (every cilium clicked on every frame, "
                              "polynomial fit per frame; Chioccioli et al. 2019)",
        manual_method="frame-by-frame",
        crop_x=crop[0], crop_y=crop[1], crop_w=crop[2], crop_h=crop[3],
        first_frame=f_lo, last_frame=f_hi, n_frames=int(T), duration_s=round(T / fps, 4),
        n_cilia=C, n_points=N, n_clicks=len(points), n_cilium_frames_marked=int(marked.sum()),
        marked_fraction=round(float(valid.mean()), 4), reliable_fraction=round(float(valid.mean()), 4),
        n_outlier_frames=0, cilia=cilia_rows, true_fps=fps, um_per_px=cal,
        file_fps_tag=container_fps(path), runtime_s=round(time.time() - t_start, 1),
        analysed_at=datetime.now().isoformat(timespec="seconds"))

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(dict(summary=summary, settings=asdict(s)), f, indent=2)
    first_xy = np.array([traj[np.flatnonzero(has[:, j])[0], j] if has[:, j].any() else [np.nan] * 2
                         for j in range(N)])
    np.savez_compressed(
        out_dir / "tracks.npz", xy_px=traj.astype(np.float32), xy_raw_px=traj.astype(np.float32),
        valid=valid, marked=marked, n_clicks=n_clicks, length_px=length_px.astype(np.float32),
        poly_x=poly_x, poly_y=poly_y, step_fb_error_px=np.zeros((T, N), np.float32),
        outlier_frames=np.zeros(T, bool), cilium_id=cil, point_index=order,
        frame=np.arange(T) + f_lo, time_s=np.arange(T) / fps, seed_px=first_xy.astype(np.float32),
        crop=np.array(crop), fps=fps, um_per_px=cal)
    with open(out_dir / "cilia.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cilia_rows[0]))
        w.writeheader()
        w.writerows(cilia_rows)
    with open(out_dir / "clicks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cilium", "frame", "order_from_base", "x_px", "y_px"])
        for (fr, c0) in sorted(groups, key=lambda k: (uniq.index(k[1]) if k[1] in uniq else 99, k[0])):
            if c0 in uniq:
                for i, (x, y) in enumerate(groups[(fr, c0)]):
                    w.writerow([uniq.index(c0) + 1, fr, i, f"{x:.2f}", f"{y:.2f}"])
    with open(out_dir / "points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point_id", "cilium", "index_from_base", "fraction_of_length", "excursion_um",
                    "speed_median_um_s", "speed_p95_um_s", "motion_axis_deg", "marked_fraction"])
        for j in range(N):
            w.writerow([j, cil[j] + 1, order[j], f"{order[j] / max(K - 1, 1):.3f}",
                        *("" if not np.isfinite(v) else f"{v:.3f}"
                          for v in (exc[j], sp_med[j], sp_p95[j], axis_deg[j])),
                        f"{valid[:, j].mean():.3f}"])
    if s.save_csv:
        fr = np.repeat(np.arange(T) + f_lo, N)
        data = np.column_stack([np.tile(np.arange(N), T), np.tile(cil + 1, T), np.tile(order, T),
                                fr, fr / fps, traj.reshape(-1, 2), traj_um.reshape(-1, 2),
                                valid.reshape(-1)])
        data = data[has.reshape(-1)]
        np.savetxt(out_dir / "tracks.csv", data, delimiter=",",
                   fmt=["%d", "%d", "%d", "%d", "%.5f", "%.3f", "%.3f", "%.4f", "%.4f", "%d"],
                   header="point_id,cilium,index_from_base,frame,time_s,x_px,y_px,x_um,y_um,marked",
                   comments="")
    trajc = traj - [px0, py0]
    region = (crop[0] - px0, crop[1] - py0, crop[2], crop[3])
    if s.save_video:
        write_overlay_video(out_dir / "tracking_overlay.mp4", raw, region, trajc, valid, sr,
                            first_xy, cilium_id=cil, point_index=order)
    if s.save_plots:
        disp = np.zeros((T, N))
        disp[1:] = np.sqrt((np.diff(traj, axis=0) ** 2).sum(axis=2)) * cal
        save_manual_overview(out_dir / "tracking_overview.png", path.name, first, crop, raw, region,
                             trajc, valid, cil, order, disp, None, sr, summary, length_px=length_px)
    return summary


def _r(v, nd=3):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def _main_frequency(xy_um: np.ndarray, ok: np.ndarray, fps: float, s: Settings):
    """Dominant frequency of a point's motion along its main axis (Hz), or nan. Uses all
    frames with a position (the reliability flag is too strict on short real clips)."""
    ok = np.isfinite(xy_um).all(axis=1)
    if ok.sum() < 64:
        return float("nan")
    from scipy import signal
    xy = xy_um - np.nanmean(xy_um[ok], axis=0)
    _, _, vt = np.linalg.svd(np.nan_to_num(xy[ok]), full_matrices=False)
    proj = np.nan_to_num(xy @ vt[0])
    nper = int(min(len(proj), 2 ** int(math.log2(max(64, fps)))))
    f, P = signal.welch(proj, fs=fps, nperseg=nper, detrend="linear")
    band = (f >= s.beat_min_hz) & (f <= s.beat_max_hz)
    return float(f[band][np.argmax(P[band])]) if band.any() else float("nan")


def save_manual_overview(path, name, first, crop, raw, region, traj, valid, cil, order, disp,
                         outlier, s, sm, length_px=None):
    """outlier=None (frame-by-frame mode): no outlier filter; the last panel shows each
    cilium's length over time instead (length_px (T, n_cilia))."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from point_tool import cilium_colours

    x, y, w, h = region
    cx, cy, cw, ch = crop
    rel = traj - [x, y]
    n_c = int(cil.max()) + 1
    cols = [tuple(c / 255 for c in col[::-1]) for col in cilium_colours(n_c)]
    tt = 1000 * np.arange(len(traj)) / s.true_fps
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    if outlier is None:
        fig.suptitle(f"{name}  |  frame by frame: {n_c} cilia, frames {sm['first_frame']}-"
                     f"{sm['last_frame']}  |  marked {100 * sm['marked_fraction']:.0f}% of positions "
                     f"(rest interpolated or empty)", fontsize=12)
    else:
        fig.suptitle(f"{name}  |  manual selection: {sm['n_points']} points on {n_c} cilia  |  "
                     f"reliable {100 * sm['reliable_fraction']:.0f}% of positions  |  "
                     f"{sm['n_outlier_frames']} outlier frames", fontsize=12)
    a = ax[0, 0]
    a.imshow(first, cmap="gray")
    a.add_patch(plt.Rectangle((cx, cy), cw, ch, fill=False, ec="#f08c00", lw=1.5))
    a.set_title("Full frame + crop")
    a.axis("off")

    a = ax[0, 1]
    a.imshow(raw[0, y:y + h, x:x + w], cmap="gray", extent=(-0.5, w - 0.5, h - 0.5, -0.5))
    for j in range(traj.shape[1]):
        ok = valid[:, j]
        a.plot(rel[ok, j, 0], rel[ok, j, 1], lw=0.6, color=cols[cil[j]], alpha=0.8)
    for c in range(n_c):
        idx = np.flatnonzero(cil == c)
        idx = idx[np.argsort(order[idx])]
        t0 = np.flatnonzero(np.isfinite(rel[:, idx, 0]).all(axis=1))
        if len(t0):
            a.plot(rel[t0[0], idx, 0], rel[t0[0], idx, 1], "-o", ms=3, lw=1.2, color=cols[c])
    a.set_xlim(-0.5, w - 0.5)
    a.set_ylim(h - 0.5, -0.5)
    a.set_title("Point paths (" + ("marked" if outlier is None else "reliable")
                + " frames); line = cilium on its first frame")
    a.axis("off")

    a = ax[1, 0]
    for c in range(n_c):
        idx = np.flatnonzero(cil == c)
        tip = idx[np.argmax(order[idx])]
        xy = traj[:, tip] * s.um_per_px
        # frame-by-frame: interpolated positions too (marking every 2nd frame would leave no line)
        ok = np.isfinite(xy).all(axis=1) if outlier is None else valid[:, tip]
        if ok.sum() > 3:
            xy = xy - np.nanmean(xy[ok], axis=0)
            _, _, vt = np.linalg.svd(np.nan_to_num(xy[ok]), full_matrices=False)
            a.plot(tt, np.where(ok, xy @ vt[0], np.nan), lw=0.9, color=cols[c], label=f"cilium {c + 1} tip")
    a.set_xlabel("Time (ms)")
    a.set_ylabel("Tip displacement along main axis (µm)")
    a.legend(frameon=False, fontsize=8)
    a.set_title("Tip motion")

    a = ax[1, 1]
    if outlier is None:
        for c in range(n_c):
            L = length_px[:, c] * s.um_per_px
            a.plot(tt, L, ".", ms=2, color=cols[c], label=f"cilium {c + 1}")
        a.set_xlabel("Time (ms)")
        a.set_ylabel("Fitted length (µm)")
        a.legend(frameon=False, fontsize=8)
        a.set_title("Cilium length on marked frames (tip leaving focus shows as drops)")
        for a in ax.ravel():
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return
    a.plot(tt, disp.max(axis=1) * s.true_fps, color="#495057", lw=0.7, label="peak point speed")
    a.plot(tt, disp.mean(axis=1) * s.true_fps, color="#1c7ed6", lw=0.7, label="mean point speed")
    if outlier.any():
        a.scatter(tt[outlier], disp.max(axis=1)[outlier] * s.true_fps, color="#e03131", s=12,
                  zorder=3, label="outlier frames")
    a.set_xlabel("Time (ms)")
    a.set_ylabel("µm/s")
    a.legend(frameon=False, fontsize=8)
    a.set_title("Per-frame motion (outlier filter: peak > mean + 3 SD)")
    for a in ax.ravel():
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_points_csv(path, seeds_full, exc, sp_med, sp_p95, axis_deg, valid, s):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point_id", "seed_x_px", "seed_y_px", "excursion_um", "speed_median_um_s",
                    "speed_p95_um_s", "motion_axis_deg", "reliable_fraction"])
        for j in range(len(seeds_full)):
            w.writerow([j, f"{seeds_full[j, 0]:.1f}", f"{seeds_full[j, 1]:.1f}",
                        *("" if not np.isfinite(v) else f"{v:.3f}"
                          for v in (exc[j], sp_med[j], sp_p95[j], axis_deg[j])),
                        f"{valid[:, j].mean():.3f}"])


def write_tracks_csv(path, traj_full, valid, chain_fb, s):
    """Long format: one row per point per frame."""
    T, N, _ = traj_full.shape
    fr = np.repeat(np.arange(T) + s.start_frame, N)
    pid = np.tile(np.arange(N), T)
    xy = traj_full.reshape(-1, 2)
    fb = np.minimum(chain_fb.reshape(-1), 99.0)
    data = np.column_stack([pid, fr, fr / s.true_fps, xy, xy * s.um_per_px, fb, valid.reshape(-1)])
    np.savetxt(path, data, delimiter=",", fmt=["%d", "%d", "%.5f", "%.3f", "%.3f", "%.4f", "%.4f", "%.3f", "%d"],
               header="point_id,frame,time_s,x_px,y_px,x_um,y_um,fb_error_px,reliable", comments="")


def _point_colours(seeds: np.ndarray) -> np.ndarray:
    """Colour by position along the crop's long axis, so neighbouring points share hues
    and metachronal waves show up as travelling colour bands."""
    if len(seeds) == 0:
        return np.zeros((0, 3), np.uint8)
    ax = 0 if np.ptp(seeds[:, 0]) >= np.ptp(seeds[:, 1]) else 1
    v = seeds[:, ax] - seeds[:, ax].min()
    v = (255 * v / max(v.max(), 1)).astype(np.uint8)
    return cv2.applyColorMap(v.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)


def write_overlay_video(path, raw, region, traj, valid, s, seeds, cilium_id=None, point_index=None):
    """The cropped video, enlarged, with each tracked point and a short motion trail.
    Points with an unreliable position are drawn as small grey dots."""
    x, y, w, h = region
    k = int(np.clip(round(540 / min(w, h)), 1, 8))
    k = max(1, min(k, int(1600 / w)))
    W, H = w * k, h * k
    T, N = traj.shape[:2]
    rel = (traj - [x, y] + 0.5) * k - 0.5
    if cilium_id is not None:   # manual mode: one colour per cilium, points joined base -> tip
        from point_tool import cilium_colours
        cc = cilium_colours(int(cilium_id.max()) + 1)
        cols = [cc[c] for c in cilium_id]
        chains = [np.flatnonzero(cilium_id == c)[np.argsort(point_index[cilium_id == c])]
                  for c in range(int(cilium_id.max()) + 1)]
    else:
        cols = [tuple(int(c) for c in col) for col in _point_colours(seeds)]
        chains = []
    vw = open_mp4_writer(path, s.overlay_fps, (W + W % 2, H + H % 2))
    tail = s.overlay_tail_frames
    for t in range(T):
        img = cv2.resize(raw[t, y:y + h, x:x + w], (W, H), interpolation=cv2.INTER_CUBIC)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        t0 = max(0, t - tail)
        for idx in chains:
            if len(idx) > 1 and np.isfinite(rel[t, idx]).all():
                cv2.polylines(img, [np.round(rel[t, idx] * 4).astype(np.int32)], False,
                              cols[idx[0]], 2, cv2.LINE_AA, shift=2)
        for j in range(N):
            if not np.isfinite(rel[t, j]).all():
                continue
            if not valid[t, j]:
                cv2.circle(img, tuple(np.round(rel[t, j]).astype(int)), 1, (150, 150, 150), -1)
                continue
            seg = rel[t0:t + 1, j][valid[t0:t + 1, j]]
            if len(seg) > 1:
                cv2.polylines(img, [np.round(seg * 4).astype(np.int32)], False, cols[j], 1,
                              cv2.LINE_AA, shift=2)
            cv2.circle(img, tuple(np.round(rel[t, j] * 4).astype(int)), max(2, k // 2) * 4,
                       cols[j], -1, cv2.LINE_AA, shift=2)
        label = f"frame {t + s.start_frame}  t = {1000 * t / s.true_fps:.1f} ms"
        cv2.putText(img, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if W % 2 or H % 2:  # H.264 needs even dimensions
            img = cv2.copyMakeBorder(img, 0, H % 2, 0, W % 2, cv2.BORDER_REPLICATE)
        vw.write(img)
    vw.release()


def save_overview(path, name, first, crop, raw, region, activity, moving, traj, valid, exc, s, sm, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y, w, h = region
    cx, cy, cw, ch = crop
    img = raw[0, y:y + h, x:x + w]
    rel = traj - [x, y]
    rel0 = seeds - [x, y]                      # where each point was seeded (frame 0)
    N = traj.shape[1]
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f"{name}  |  {sm['status']}  |  {N} points  |  reliable "
                 f"{100 * (sm['reliable_fraction'] or 0):.0f}% of positions  |  excursion median "
                 f"{sm['excursion_median_um'] or 0:.2f} µm (p90 {sm['excursion_p90_um'] or 0:.2f})",
                 fontsize=12)
    extent = (-0.5, w - 0.5, h - 0.5, -0.5)

    a = ax[0, 0]
    a.imshow(first, cmap="gray")
    a.add_patch(plt.Rectangle((cx, cy), cw, ch, fill=False, ec="#f08c00", lw=1.5))
    a.set_title("Full frame + crop")
    a.axis("off")

    a = ax[0, 1]
    a.imshow(activity, cmap="inferno", extent=extent)
    a.contour(moving, levels=[0.5], colors="#4dabf7", linewidths=0.8, extent=extent, origin="upper")
    if N:
        a.scatter(rel0[:, 0], rel0[:, 1], s=2, c="white")
    a.set_title("Motion map, moving area (blue) and tracking points")
    a.axis("off")

    a = ax[0, 2]
    a.imshow(img, cmap="gray", extent=extent)
    if N:
        cols = _point_colours(seeds)[:, ::-1] / 255
        for j in range(0, N, max(1, N // 400)):
            ok = valid[:, j]
            a.plot(rel[ok, j, 0], rel[ok, j, 1], lw=0.5, color=cols[j], alpha=0.8)
    a.set_xlim(-0.5, w - 0.5)
    a.set_ylim(h - 0.5, -0.5)
    a.set_title("Trajectories (reliable frames)")
    a.axis("off")

    a = ax[1, 0]
    if N and np.isfinite(exc).any():
        # clearly moving points (top quarter of excursion, ignoring the extreme 5% that are
        # often tracking failures), then the 4 most reliable of those
        relf = valid.mean(axis=0)
        fin = np.isfinite(exc)
        lo, hi = np.percentile(exc[fin], [75, 95])
        cand = np.flatnonzero(fin & (exc >= lo) & (exc <= hi))
        pick = cand[np.argsort(relf[cand])[::-1][:4]]
        tt = 1000 * np.arange(len(traj)) / s.true_fps
        for j in pick:
            xy = traj[:, j] * s.um_per_px
            xy = xy - np.nanmean(xy[valid[:, j]], axis=0)
            _, _, vt = np.linalg.svd(np.nan_to_num(xy[valid[:, j]]), full_matrices=False)
            a.plot(tt, np.where(valid[:, j], xy @ vt[0], np.nan), lw=0.9)
        a.set_xlabel("Time (ms)")
        a.set_ylabel("Displacement along main axis (µm)")
    else:
        a.text(0.5, 0.5, "no tracked points", ha="center", va="center", transform=a.transAxes)
    a.set_title("Example tracked points (clear motion, most reliable)")

    a = ax[1, 1]
    if N:
        sc = a.scatter(rel0[:, 0], rel0[:, 1], c=exc, s=8, cmap="viridis")
        fig.colorbar(sc, ax=a, fraction=0.046, label="µm")
        a.set_xlim(-0.5, w - 0.5)
        a.set_ylim(h - 0.5, -0.5)
        a.set_aspect("equal")
    a.set_title("Excursion per point (2nd-98th percentile range)")
    a.axis("off")

    a = ax[1, 2]
    if N:
        tt = 1000 * np.arange(len(traj)) / s.true_fps
        a.plot(tt, 100 * valid.mean(axis=1), color="#1c7ed6", lw=0.8)
        a.set_ylim(0, 102)
        a.set_xlabel("Time (ms)")
        a.set_ylabel("% of points reliable")
    a.set_title("Tracking reliability over time")

    for a in ax.ravel():
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# =============================================================================
# CLI
# =============================================================================
def resolve(p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (PROJECT_DIR / path)


def parse_args(argv):
    ap = argparse.ArgumentParser(description="Crop, then track beating cilia in HSVM video.")
    ap.add_argument("--video", help="video file, TIFF stack, or folder of videos")
    ap.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                    help="crop in pixels (skips the crop window)")
    ap.add_argument("--reuse-crop", action="store_true",
                    help="use the crop saved in crops.csv without asking (asks if none saved)")
    ap.add_argument("--fps", type=float, help="true acquisition frame rate (default 500)")
    ap.add_argument("--um-per-px", type=float, help="calibration in µm per pixel (default 0.20)")
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--spacing", type=int, help="tracking-point spacing in px (default 3)")
    ap.add_argument("--seed-all", action="store_true",
                    help="track points over the whole crop, not just the moving area")
    ap.add_argument("--clahe", action="store_true", help="contrast enhancement for faint videos")
    ap.add_argument("--out", default="results", help="output folder (default results/)")
    ap.add_argument("--no-csv", action="store_true", help="skip tracks.csv (tracks.npz is always written)")
    ap.add_argument("--no-video", action="store_true", help="skip tracking_overlay.mp4")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--method", choices=["track", "freQ", "both"], default=None,
                    help="'track' (default) = follow points on the cilia; 'freQ' = FreQ-style "
                         "beat-frequency map from per-pixel intensity spectra, no tracking "
                         "(robust on poor footage; results/<video>/freq/); 'both' = both")
    ap.add_argument("--manual-selection", action="store_true",
                    help="after cropping, click points along each cilium (base to tip) to be "
                         "tracked. Results go to results/<video>/manual_<method>/")
    ap.add_argument("--manual-method", choices=["dis", "farneback", "frame-by-frame"], default=None,
                    help="tracker for --manual-selection: 'dis' (default) = DIS optical flow from "
                         "reference frames, with snapping onto cilia and drift correction; "
                         "'farneback' = Farneback optical flow frame to frame, as in the original "
                         "Colab script; 'frame-by-frame' = no tracker, you click every cilium on "
                         "every frame (Chioccioli et al. 2019), the reference to compare against. "
                         "With frame-by-frame, --start-frame / --max-frames set the frames shown")
    ap.add_argument("--reuse-points", action="store_true",
                    help="with --manual-selection: use the points saved in manual_points.csv "
                         "without opening the selection window")
    ap.add_argument("--review", action="store_true",
                    help="open the review window on existing results (no tracking)")
    ap.add_argument("--no-review", action="store_true",
                    help="don't open the review window after tracking a single video")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    cfg = dict(CONFIG)
    if a.video:
        cfg.update(video=a.video, crop=None)
    if a.crop:
        cfg["crop"] = tuple(a.crop)
    if a.reuse_crop:
        cfg["reuse_crop"] = True
    a.manual_selection = a.manual_selection or bool(cfg.get("manual_selection"))
    a.manual_method = a.manual_method or cfg.get("manual_method", "dis")
    if a.manual_method == "frame-by-frame":
        a.manual_selection = True
    fbf = a.manual_method == "frame-by-frame"
    a.method = a.method or cfg.get("method", "track")
    if a.manual_selection and a.method != "track":
        raise SystemExit("--method freQ/both does not combine with manual selection")
    s = Settings(true_fps=a.fps or float(cfg["true_fps"]),
                 um_per_px=a.um_per_px or float(cfg["um_per_px"]),
                 start_frame=a.start_frame, max_frames=a.max_frames, use_clahe=a.clahe,
                 seed_where="all" if a.seed_all else "moving",
                 save_csv=not a.no_csv, save_video=not a.no_video, save_plots=not a.no_plots,
                 manual_method=a.manual_method)
    if a.spacing:
        s.seed_spacing_px = a.spacing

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

    def results_dir(vp):
        if a.manual_selection:
            return out_root / vp.stem / f"manual_{a.manual_method.replace('-', '_')}"
        return out_root / vp.stem

    if a.review:   # look at existing results only
        if a.method == "freQ":
            raise SystemExit("--review shows tracked points; for --method freQ open "
                             "results/<video>/freq/freq_overview.png")
        import review_tool
        for vp in videos:
            res = results_dir(vp)
            if not (res / "tracks.npz").exists():
                print(f"{vp.name}: no results in {res}, track it first")
                continue
            print(f"{vp.name}: opening review window")
            review_tool.review(vp, res, iter_frames)
        return
    if cfg["crop"] and len(videos) > 1:
        raise SystemExit("--crop applies to a single video; for a folder, crop each one in the window")

    # ---- step 1: crops for every video, up front ----
    saved = load_crops()
    jobs = []
    for vp in videos:
        if cfg["crop"]:
            crop = tuple(cfg["crop"])
        elif cfg["reuse_crop"] and vp.name in saved:
            crop = saved[vp.name]
            print(f"{vp.name}: using saved crop {crop}")
        else:
            print(f"{vp.name}: opening crop window (drag a box around the cilia, ENTER, then confirm)")
            crop = crop_tool.select_crop(vp, iter_frames, s.um_per_px, initial=saved.get(vp.name))
            if crop is None:
                print(f"{vp.name}: skipped")
                continue
        save_crop(vp, crop)
        jobs.append((vp, crop))

    # ---- step 1b (manual selection): click the points to track, also up front ----
    manual = {}
    if a.manual_selection:
        import point_tool
        import frame_tool
        pfile = PROJECT_DIR / (frame_tool.POINTS_FILE_NAME if fbf else point_tool.POINTS_FILE_NAME)
        saved_pts = point_tool.load_points(pfile)
        kept = []
        for vp, crop in jobs:
            x, y, w, h = crop
            all_prev = saved_pts.get(vp.name, [])
            prev = [q for q in all_prev if x <= q["x"] < x + w and y <= q["y"] < y + h]
            if a.reuse_points and prev:
                pts = prev
                print(f"{vp.name}: using {len(pts)} saved points")
            elif fbf:
                # clicks outside this crop or outside the frames shown are kept in the file as they are
                f_hi = s.start_frame + (s.max_frames or 10 ** 9)
                shown = [q for q in prev if s.start_frame <= q["frame"] < f_hi]
                hidden = [q for q in all_prev if q not in shown]
                if hidden:
                    print(f"{vp.name}: note: {len(hidden)} saved clicks are outside this crop or frame "
                          "range; they are kept in the file but not shown or analysed")
                print(f"{vp.name}: opening frame-by-frame window (click each cilium base -> tip on "
                      "every frame; RIGHT = next frame, N = next cilium, ENTER = analyse, ESC = save + quit)")
                pts, accepted = frame_tool.annotate(
                    vp, crop, iter_frames, s.start_frame, s.max_frames, initial=shown,
                    autosave=lambda q, vp=vp, hid=hidden: point_tool.save_points(
                        pfile, vp.name, hid + q, per_frame=True))
                point_tool.save_points(pfile, vp.name, hidden + pts, per_frame=True)
                if not accepted or not pts:
                    print(f"{vp.name}: {len(pts)} clicks saved to {pfile.name}, not analysed "
                          "(rerun the same command to continue marking)")
                    continue
                manual[vp.name] = pts
                kept.append((vp, crop))
                continue
            else:
                print(f"{vp.name}: opening point window (click along each cilium, base first; "
                      "N = next cilium, ENTER = track)")
                pts = point_tool.select_points(vp, crop, iter_frames, initial=prev)
                if not pts:
                    print(f"{vp.name}: skipped (no points)")
                    continue
            if not fbf:     # (frame-by-frame with --reuse-points: the file is left as it is)
                point_tool.save_points(pfile, vp.name, pts)
            manual[vp.name] = pts
            kept.append((vp, crop))
        jobs = kept

    # ---- step 2: track ----
    for vp, crop in jobs:
        print(f"\n=== {vp.name} ===")
        cf = container_fps(vp)
        if cf and abs(cf - s.true_fps) > 1:
            print(f"  note: file says {cf:g} fps, using true fps = {s.true_fps:g}")
        out = results_dir(vp)
        if fbf:
            try:
                sm = analyse_frame_by_frame(vp, crop, manual[vp.name], s, out)
            except (ValueError, IOError) as e:
                print(f"  SKIPPED: {e}")
                continue
            print(f"  marked:            {sm['n_cilium_frames_marked']} cilium-frames, frames "
                  f"{sm['first_frame']}-{sm['last_frame']} ({100 * sm['marked_fraction']:.1f}% of "
                  "positions clicked, the rest interpolated or empty)")
            for c in sm["cilia"]:
                print(f"  cilium {c['cilium']}:  {c['frames_marked']} frames marked "
                      f"(+{c['frames_interpolated']} interpolated), length {c['length_median_um']} µm, "
                      f"tip excursion {c['tip_excursion_um']} µm, tip speed median "
                      f"{c['tip_speed_median_um_s']} / p95 {c['tip_speed_p95_um_s']} µm/s, "
                      f"main frequency {c['tip_main_frequency_hz']} Hz")
            print(f"  -> {out}")
            if len(jobs) == 1 and not a.no_review:
                import review_tool
                print("  opening review window (SPACE play/pause, arrows step, Q close)")
                review_tool.review(vp, out, iter_frames)
            continue
        if a.method in ("freQ", "both"):
            fout = out_root / vp.stem / "freq"
            try:
                fs = analyse_freq(vp, crop, s, fout)
            except (ValueError, IOError) as e:
                print(f"  SKIPPED (freq): {e}")
                fs = None
            if fs and fs["status"] == "beating detected":
                print(f"  CBF (field):       {fs['cbf_field_hz']:.2f} Hz  (pixel median "
                      f"{fs['cbf_median_hz']:.2f}, IQR {fs['cbf_p25_hz']:.2f}-{fs['cbf_p75_hz']:.2f} Hz)")
                print(f"  active area:       {100 * fs['active_fraction_of_crop']:.0f}% of crop, "
                      f"median SNR {fs['snr_median']:.0f}, peak FWHM {fs['field_peak_fwhm_hz']:.2f} Hz")
                if fs["metachronal_wavelength_um"]:
                    print(f"  metachronal wave:  {fs['metachronal_wavelength_um']} µm, travelling "
                          f"{fs['metachronal_direction_deg']:.0f}° (strength "
                          f"{fs['metachronal_wave_strength']:.2f})")
                if fs["cbf_over_time_sd_hz"] is not None:
                    print(f"  CBF over time:     SD {fs['cbf_over_time_sd_hz']:.2f} Hz, range "
                          f"{fs['cbf_over_time_range_hz']:.2f} Hz")
            elif fs:
                print(f"  freq:              {fs['status']}")
            if fs:
                print(f"  -> {fout}")
            if a.method == "freQ":
                continue
        if a.manual_selection:
            try:
                sm = analyse_manual(vp, crop, manual[vp.name], s, out)
            except (ValueError, IOError) as e:
                print(f"  SKIPPED: {e}")
                continue
            print(f"  points:            {sm['n_points']} on {sm['n_cilia']} cilia "
                  f"(reliable positions {100 * sm['reliable_fraction']:.1f}%)")
            print(f"  outlier frames:    {sm['n_outlier_frames']} (peak motion > "
                  f"{sm['outlier_threshold_um_per_frame']:.3f} µm/frame)")
            for c in sm["cilia"]:
                print(f"  cilium {c['cilium']}:  tip excursion {c['tip_excursion_um']} µm, "
                      f"tip speed median {c['tip_speed_median_um_s']} / p95 {c['tip_speed_p95_um_s']} µm/s, "
                      f"main frequency {c['tip_main_frequency_hz']} Hz")
            print(f"  -> {out}")
            if len(jobs) == 1 and not a.no_review:
                import review_tool
                print("  opening review window (SPACE play/pause, arrows step, Q close)")
                review_tool.review(vp, out, iter_frames)
            continue
        try:
            sm = analyse_video(vp, crop, s, out)
        except (ValueError, IOError) as e:
            print(f"  SKIPPED: {e}")
            continue
        print(f"  status:            {sm['status']}")
        print(f"  tracking points:   {sm['n_points']}  (reliable positions "
              f"{100 * (sm['reliable_fraction'] or 0):.1f}%, step FB error median "
              f"{sm['median_step_fb_error_px'] or 0:.2f} px)")
        print(f"  chain to frame 0:  median {sm.get('chain_depth_median', 0):.0f} steps, "
              f"max {sm.get('chain_depth_max', 0)}")
        print(f"  excursion:         median {sm['excursion_median_um'] or 0:.2f} µm, "
              f"p90 {sm['excursion_p90_um'] or 0:.2f} µm")
        print(f"  time:              {sm['runtime_s']:.0f} s")
        print(f"  -> {out}")
        if len(jobs) == 1 and not a.no_review:
            import review_tool
            print("  opening review window (SPACE play/pause, arrows step, Q close)")
            review_tool.review(vp, out, iter_frames)


if __name__ == "__main__":
    main()
