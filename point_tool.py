"""
Manual point selection: click points along a cilium's length; they are then tracked.

Used with  cilia_tracking.py --manual-selection  (after the crop step). The crop is shown
enlarged; click from the BASE of a cilium towards its TIP, so the first point of each
cilium is its base and the last is its tip.

Controls
  left click     add a point to the current cilium
  right click    delete the nearest point
  N              start a new cilium (each cilium gets its own colour)
  Z / BACKSPACE  undo the last point
  C              clear all points
  SPACE          play / pause the video (to see where the cilia move)
  LEFT / RIGHT   step one frame (also A / D); the slider jumps
  M              motion heat-map on / off (beating cilia light up)
  ENTER          accept and track
  ESC            skip this video

Points are tracked from the frame they were clicked on (forwards and backwards), so
pause on a frame where the cilium is clearly visible before clicking. Selections are
saved in manual_points.csv and pre-loaded next time.
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

KEYS_LEFT = {63234, 2424832, 65361, ord("a"), ord("A")}
KEYS_RIGHT = {63235, 2555904, 65363, ord("d"), ord("D")}
HEADER_H = 78
PREVIEW_FRAMES = 300


def cilium_colours(n: int):
    """Distinct BGR colours for n cilia."""
    base = [(0, 200, 255), (255, 120, 0), (80, 220, 80), (255, 0, 200), (0, 90, 255),
            (255, 255, 0), (200, 120, 255), (0, 255, 170), (120, 180, 255), (255, 60, 60)]
    return [base[i % len(base)] for i in range(n)]


class PointSelector:
    """State + rendering for the point-selection window (window-free, so it can be tested).
    frames: (T, h, w) uint8 of the crop region; offset: (x, y) of the crop in the full frame.
    Points are stored as dicts {cilium, x, y, frame} in FULL-FRAME pixel coordinates."""

    def __init__(self, frames, offset, motion=None, name="", initial=None, max_display=(1280, 820)):
        self.frames = frames
        self.T, self.h, self.w = frames.shape
        self.ox, self.oy = offset
        self.motion = motion
        self.name = name
        self.k = max(1.0, min(max_display[0] / self.w, (max_display[1] - HEADER_H) / self.h, 10.0))
        self.k = max(self.k, min(720 / self.w, 10.0))      # wide enough for the instructions
        self.size = (int(round(self.w * self.k)), int(round(self.h * self.k)))
        self.points = [dict(p) for p in (initial or [])]
        self.cilium = max((p["cilium"] for p in self.points), default=0)
        self.t = int(self.points[0]["frame"]) if self.points else 0
        self.playing = False
        self.show_motion = False

    # ---------------- coordinates ----------------
    def to_full(self, px, py):
        return ((px + 0.5) / self.k - 0.5 + self.ox, (py - HEADER_H + 0.5) / self.k - 0.5 + self.oy)

    def to_disp(self, x, y):
        return (int(round(((x - self.ox) + 0.5) * self.k - 0.5)),
                int(round(((y - self.oy) + 0.5) * self.k - 0.5)) + HEADER_H)

    # ---------------- input ----------------
    def on_mouse(self, event, px, py, flags=0, param=None):
        if py < HEADER_H:
            return
        x, y = self.to_full(px, py)
        if event == cv2.EVENT_LBUTTONDOWN:
            if not (self.ox <= x < self.ox + self.w and self.oy <= y < self.oy + self.h):
                return
            self.playing = False
            self.points.append(dict(cilium=self.cilium, x=float(x), y=float(y), frame=int(self.t)))
        elif event == cv2.EVENT_RBUTTONDOWN and self.points:
            d = [np.hypot(p["x"] - x, p["y"] - y) for p in self.points]
            j = int(np.argmin(d))
            if d[j] * self.k <= 15:
                self.points.pop(j)

    def handle_key(self, k):
        """Returns 'accept', 'cancel' or None."""
        if k < 0:
            return None
        kk = k & 0xFF
        if k in KEYS_LEFT:
            self.playing = False
            self.t = max(0, self.t - 1)
        elif k in KEYS_RIGHT:
            self.playing = False
            self.t = min(self.T - 1, self.t + 1)
        elif kk in (10, 13):
            if self.points:
                return "accept"
        elif kk == 32:
            self.playing = not self.playing
        elif kk in (ord("n"), ord("N")):
            if any(p["cilium"] == self.cilium for p in self.points):
                self.cilium += 1
        elif kk in (ord("z"), ord("Z"), 8, 127):
            if self.points:
                self.points.pop()
        elif kk in (ord("c"), ord("C")):
            self.points = []
            self.cilium = 0
        elif kk in (ord("m"), ord("M")):
            self.show_motion = not self.show_motion
        elif kk in (27, ord("q"), ord("Q")):
            return "cancel"
        return None

    def tick(self):
        if self.playing:
            self.t = (self.t + 1) % self.T

    # ---------------- drawing ----------------
    def render(self):
        g = cv2.cvtColor(self.frames[self.t], cv2.COLOR_GRAY2BGR)
        if self.show_motion and self.motion is not None:
            g = cv2.addWeighted(g, 0.45, cv2.applyColorMap(self.motion, cv2.COLORMAP_INFERNO), 0.55, 0)
        img = cv2.resize(g, self.size, interpolation=cv2.INTER_CUBIC)
        img = np.vstack([np.zeros((HEADER_H, img.shape[1], 3), np.uint8), img])
        n_cil = max((p["cilium"] for p in self.points), default=-1) + 1
        cols = cilium_colours(max(n_cil, self.cilium + 1))
        for c in range(n_cil):
            pts = [p for p in self.points if p["cilium"] == c]
            if len(pts) > 1:
                poly = np.array([self.to_disp(p["x"], p["y"]) for p in pts], np.int32)
                cv2.polylines(img, [poly], False, cols[c], 1, cv2.LINE_AA)
            for i, p in enumerate(pts):
                here = p["frame"] == self.t
                q = self.to_disp(p["x"], p["y"])
                cv2.circle(img, q, 5, cols[c], -1 if here else 1, cv2.LINE_AA)
                if i == 0:                                   # base marker
                    cv2.circle(img, q, 9, cols[c], 1, cv2.LINE_AA)
        n_c = len({p["cilium"] for p in self.points})
        lines = [f"{self.name}: click points along a cilium, BASE first then towards the TIP",
                 f"frame {self.t}/{self.T - 1} {'playing' if self.playing else 'paused'}   "
                 f"{len(self.points)} points on {n_c} cilia   current cilium #{self.cilium + 1}   "
                 "(filled = clicked on this frame, big ring = base)",
                 "ENTER track  N new cilium  Z undo  R-click delete  C clear  SPACE play  "
                 "<-/-> step  M motion  ESC skip"]
        for i, line in enumerate(lines):
            cv2.putText(img, line, (8, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return img

    # ---------------- window loop ----------------
    def run(self):
        win = "Select points along the cilia - cilia tracking"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)
        state = {"last": -1}

        def on_slider(v):
            if v != state["last"]:
                self.t = v
                self.playing = False

        cv2.createTrackbar("frame", win, self.t, max(self.T - 1, 1), on_slider)
        result = None
        try:
            while result is None:
                cv2.imshow(win, self.render())
                if state["last"] != self.t:
                    state["last"] = self.t
                    cv2.setTrackbarPos("frame", win, self.t)
                k = cv2.waitKeyEx(30)
                result = self.handle_key(k)
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    result = "cancel"
                self.tick()
        finally:
            cv2.destroyWindow(win)
            for _ in range(5):
                cv2.waitKey(1)
        return self.points if result == "accept" else None


# ---------------- saved selections ----------------
POINTS_FILE_NAME = "manual_points.csv"


def load_points(path: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    if path.exists():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                out.setdefault(r["video"], []).append(
                    dict(cilium=int(r["cilium"]), x=float(r["x"]), y=float(r["y"]), frame=int(r["frame"])))
    return out


def save_points(path: Path, video_name: str, points: list[dict], per_frame: bool = False) -> None:
    """per_frame: number the points from the base on each frame separately (frame-by-frame
    tracking, where every frame has its own clicks), instead of once per cilium."""
    allp = load_points(path)
    allp[video_name] = points
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "cilium", "order", "frame", "x", "y"])
        for name in sorted(allp):
            order = {}
            for p in allp[name]:
                key = (p["cilium"], p["frame"]) if per_frame else p["cilium"]
                i = order.get(key, 0)
                order[key] = i + 1
                w.writerow([name, p["cilium"], i, p["frame"], f"{p['x']:.2f}", f"{p['y']:.2f}"])


def select_points(path: Path, crop, iter_frames, initial=None):
    """Open the point-selection window on the cropped video. Returns a list of points
    ({cilium, x, y, frame}, full-frame px) or None if skipped."""
    x, y, w, h = crop
    frames = np.array([g[y:y + h, x:x + w] for g in iter_frames(path, 0, PREVIEW_FRAMES)])
    std = frames.astype(np.float32).std(axis=0)
    lo, hi = np.percentile(std, [1, 99.7])
    motion = np.clip((std - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    initial = [p for p in (initial or []) if p["frame"] < len(frames)]
    return PointSelector(frames, (x, y), motion, name=path.name, initial=initial).run()
