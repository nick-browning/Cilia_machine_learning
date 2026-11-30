"""
Frame-by-frame manual tracking: you mark every cilium on every frame yourself.

This is the method of Chioccioli, Feriani et al. 2019 (bioRxiv 614966, section 1.3.1):
on each frame the user clicks points along the cilium from base to tip (about 7), and
the cilium shape on that frame is the fit of two 4th-degree polynomials x(s), y(s) in
cumulative distance s along the clicks. No optical flow is involved, so there is no drift:
it is the slow but direct reference that the automatic trackers can be compared against.

Used with  cilia_tracking.py --manual-selection --manual-method frame-by-frame

Controls
  left click     add a point to the current cilium on this frame (base first, then to the tip)
  drag a point   move it (clicking a point of another cilium also makes that cilium current)
  right click    delete the nearest point on this frame
  Z / BACKSPACE  undo the current cilium's last point on this frame
  X              clear the current cilium on this frame
  N              start a new cilium           TAB  switch to the next cilium
  LEFT / RIGHT   previous / next frame (also A / D); [ and ] change the step (1, 2, 3, 5, 10)
  SPACE          play / pause               slider  jump to a frame
  G              ghost of each cilium on the previous marked frame on / off
  M              motion heat-map on / off
  ENTER          finish and analyse
  ESC / Q        save and quit without analysing (continue later: the marks are pre-loaded)

Marks are saved to manual_points_frame_by_frame.csv when the window closes and every
15 s while it is open. Frames you skip (for example with a step of 2) are filled by
linear interpolation between marked frames and flagged as not marked.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from numpy.polynomial import polynomial as npoly

from point_tool import KEYS_LEFT, KEYS_RIGHT, cilium_colours

HEADER_H = 110
STEPS = (1, 2, 3, 5, 10)
POINTS_FILE_NAME = "manual_points_frame_by_frame.csv"
GRAB_PX = 8            # display px: clicking this close to a point drags it


# ---------------- cilium shape (paper section 1.3.1) ----------------
def fit_cilium(xy, degree: int = 4):
    """Fit the clicked points (base -> tip) with x = A(s), y = B(s), polynomials of degree
    min(degree, P - 1) in the cumulative distance s between clicks. Returns (a, b, S_P) with
    ascending coefficients padded to degree + 1, or None if there are under 2 distinct points."""
    xy = np.asarray(xy, float)
    if len(xy) < 2:
        return None
    S = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    if S[-1] <= 1e-6:
        return None
    deg = min(degree, len(xy) - 1)
    a = np.zeros(degree + 1)
    b = np.zeros(degree + 1)
    a[:deg + 1] = npoly.polyfit(S, xy[:, 0], deg)
    b[:deg + 1] = npoly.polyfit(S, xy[:, 1], deg)
    return a, b, float(S[-1])


def eval_curve(a, b, length, n: int = 100) -> np.ndarray:
    s = np.linspace(0.0, length, n)
    return np.stack([npoly.polyval(s, a), npoly.polyval(s, b)], axis=1)


def resample_curve(a, b, length, n_points: int, n_eval: int = 400):
    """n_points evenly spaced in true arc length along the fitted curve (0 = base, last = tip).
    Returns (points (n_points, 2), arc length of the fitted curve)."""
    c = eval_curve(a, b, length, n_eval)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    target = np.linspace(0.0, arc[-1], n_points)
    return np.stack([np.interp(target, arc, c[:, 0]), np.interp(target, arc, c[:, 1])], axis=1), arc[-1]


# ---------------- annotation window ----------------
class FrameAnnotator:
    """State + rendering for the frame-by-frame window (window-free, so it can be tested).
    frames: (T, h, w) uint8 of the crop; offset: (x, y) of the crop in the full frame;
    start_frame: absolute frame number of frames[0]. Points are dicts {cilium, x, y, frame}
    in FULL-FRAME px with absolute frame numbers, in click order within a cilium and frame."""

    def __init__(self, frames, offset, start_frame=0, motion=None, name="", initial=None,
                 max_display=(1280, 820), autosave=None, autosave_s=15.0):
        self.frames = frames
        self.T, self.h, self.w = frames.shape
        self.ox, self.oy = offset
        self.f0 = int(start_frame)
        self.motion = motion
        self.name = name
        self.k = max(1.0, min(max_display[0] / self.w, (max_display[1] - HEADER_H) / self.h, 10.0))
        self.k = max(self.k, min(760 / self.w, 10.0))      # wide enough for the instructions
        self.size = (int(round(self.w * self.k)), int(round(self.h * self.k)))
        self.ann: dict[tuple[int, int], list[list[float]]] = {}    # (frame idx, cilium) -> [[x, y]]
        for p in initial or []:
            t = int(p["frame"]) - self.f0
            if 0 <= t < self.T:
                self.ann.setdefault((t, int(p["cilium"])), []).append([float(p["x"]), float(p["y"])])
        self.cilium = min([c for _, c in self.ann] + [0]) if self.ann else 0
        self.n_cilia = max([c for _, c in self.ann] + [0]) + 1
        marked = sorted(t for t, _ in self.ann)
        self.t = marked[-1] if marked else 0               # continue where you left off
        self.step_i = 0
        self.playing = False
        self.show_ghost = True
        self.show_motion = False
        self.drag = None                                    # (key, index) of the point being moved
        self.autosave = autosave
        self.autosave_s = autosave_s
        self._dirty = False
        self._saved_at = time.time()

    # ---------------- data ----------------
    def points(self) -> list[dict]:
        out = []
        for (t, c) in sorted(self.ann, key=lambda k: (k[1], k[0])):
            for x, y in self.ann[(t, c)]:
                out.append(dict(cilium=c, x=x, y=y, frame=t + self.f0))
        return out

    def marked_frames(self, c: int) -> list[int]:
        return sorted(t for (t, cc), v in self.ann.items() if cc == c and len(v) >= 2)

    def _changed(self):
        self._dirty = True

    def maybe_autosave(self, force=False):
        if self.autosave and self._dirty and (force or time.time() - self._saved_at > self.autosave_s):
            self.autosave(self.points())
            self._dirty = False
            self._saved_at = time.time()

    # ---------------- coordinates ----------------
    def to_full(self, px, py):
        return ((px + 0.5) / self.k - 0.5 + self.ox, (py - HEADER_H + 0.5) / self.k - 0.5 + self.oy)

    def to_disp(self, x, y):
        return (((np.asarray(x) - self.ox) + 0.5) * self.k - 0.5,
                ((np.asarray(y) - self.oy) + 0.5) * self.k - 0.5 + HEADER_H)

    def _nearest_here(self, x, y):
        """Nearest point on the current frame: (key, index, distance in display px)."""
        best = (None, None, np.inf)
        for (t, c), pts in self.ann.items():
            if t != self.t:
                continue
            for i, (px, py) in enumerate(pts):
                d = np.hypot(px - x, py - y) * self.k
                if d < best[2]:
                    best = ((t, c), i, d)
        return best

    def _clamp(self, x, y):
        return (float(np.clip(x, self.ox, self.ox + self.w - 1e-3)),
                float(np.clip(y, self.oy, self.oy + self.h - 1e-3)))

    # ---------------- input ----------------
    def on_mouse(self, event, px, py, flags=0, param=None):
        x, y = self.to_full(px, py)
        if event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            key, i = self.drag
            self.ann[key][i] = list(self._clamp(x, y))
            self._changed()
            return
        if event == cv2.EVENT_LBUTTONUP:
            self.drag = None
            return
        if py < HEADER_H:
            return
        inside = self.ox <= x < self.ox + self.w and self.oy <= y < self.oy + self.h
        if event == cv2.EVENT_LBUTTONDOWN:
            self.playing = False
            key, i, d = self._nearest_here(x, y)
            if d <= GRAB_PX:
                self.drag = (key, i)
                self.cilium = key[1]
            elif inside:
                self.ann.setdefault((self.t, self.cilium), []).append([float(x), float(y)])
                self._changed()
        elif event == cv2.EVENT_RBUTTONDOWN:
            key, i, d = self._nearest_here(x, y)
            if d <= 15:
                self.ann[key].pop(i)
                if not self.ann[key]:
                    del self.ann[key]
                self._changed()

    def handle_key(self, k):
        """Returns 'accept', 'cancel' or None."""
        if k < 0:
            return None
        kk = k & 0xFF
        step = STEPS[self.step_i]
        here = (self.t, self.cilium)
        if k in KEYS_LEFT:
            self.playing = False
            self.t = max(0, self.t - step)
        elif k in KEYS_RIGHT:
            self.playing = False
            self.t = min(self.T - 1, self.t + step)
        elif kk in (10, 13):
            if any(len(v) >= 2 for v in self.ann.values()):
                return "accept"
        elif kk == 32:
            self.playing = not self.playing
        elif kk in (ord("n"), ord("N")):
            if any(c == self.cilium for _, c in self.ann):
                self.cilium = self.n_cilia
                self.n_cilia += 1
        elif kk == 9:                                     # TAB
            self.cilium = (self.cilium + 1) % self.n_cilia
        elif kk in (ord("z"), ord("Z"), 8, 127):
            if here in self.ann:
                self.ann[here].pop()
                if not self.ann[here]:
                    del self.ann[here]
                self._changed()
        elif kk in (ord("x"), ord("X")):
            if self.ann.pop(here, None) is not None:
                self._changed()
        elif kk == ord("["):
            self.step_i = max(0, self.step_i - 1)
        elif kk == ord("]"):
            self.step_i = min(len(STEPS) - 1, self.step_i + 1)
        elif kk in (ord("g"), ord("G")):
            self.show_ghost = not self.show_ghost
        elif kk in (ord("m"), ord("M")):
            self.show_motion = not self.show_motion
        elif kk in (27, ord("q"), ord("Q")):
            return "cancel"
        return None

    def tick(self):
        if self.playing:
            self.t = (self.t + 1) % self.T

    # ---------------- drawing ----------------
    def _poly(self, xy):
        dx, dy = self.to_disp(xy[:, 0], xy[:, 1])
        return np.round(np.stack([dx, dy], axis=1) * 4).astype(np.int32)

    def _draw_cilium(self, img, pts, col, thick):
        pts = np.asarray(pts, float)
        fit = fit_cilium(pts)
        if fit is not None:
            cv2.polylines(img, [self._poly(eval_curve(*fit, 60))], False, col, thick, cv2.LINE_AA, shift=2)
        for i, (x, y) in enumerate(pts):
            q = tuple(int(v) for v in np.round(np.array(self.to_disp(x, y)) * 4))
            cv2.circle(img, q, 4 * 4, col, -1, cv2.LINE_AA, shift=2)
            if i == 0:                                     # base marker
                cv2.circle(img, q, 9 * 4, col, 1, cv2.LINE_AA, shift=2)

    def render(self):
        g = cv2.cvtColor(self.frames[self.t], cv2.COLOR_GRAY2BGR)
        if self.show_motion and self.motion is not None:
            g = cv2.addWeighted(g, 0.45, cv2.applyColorMap(self.motion, cv2.COLORMAP_INFERNO), 0.55, 0)
        img = cv2.resize(g, self.size, interpolation=cv2.INTER_CUBIC)
        img = np.vstack([np.zeros((HEADER_H, img.shape[1], 3), np.uint8), img])
        cols = cilium_colours(self.n_cilia)
        if self.show_ghost:                     # each cilium on its nearest earlier marked frame
            for c in range(self.n_cilia):
                prev = [t for t in self.marked_frames(c) if t < self.t]
                if prev:
                    fit = fit_cilium(self.ann[(prev[-1], c)])
                    if fit is not None:
                        dim = tuple(int(v * 0.55) for v in cols[c])
                        cv2.polylines(img, [self._poly(eval_curve(*fit, 60))], False, dim, 1,
                                      cv2.LINE_AA, shift=2)
        for (t, c), pts in self.ann.items():
            if t == self.t:
                self._draw_cilium(img, pts, cols[c], 3 if c == self.cilium else 1)

        # timeline: frames marked for the current cilium, and where you are
        W = img.shape[1]
        y0, y1 = HEADER_H - 14, HEADER_H - 4
        cv2.rectangle(img, (8, y0), (W - 8, y1), (60, 60, 60), -1)
        xs = lambda t: int(8 + (W - 16) * t / max(self.T - 1, 1))
        for t in self.marked_frames(self.cilium):
            cv2.line(img, (xs(t), y0), (xs(t), y1), cols[self.cilium], 1)
        cv2.line(img, (xs(self.t), y0 - 3), (xs(self.t), y1 + 3), (255, 255, 255), 2)

        here = self.ann.get((self.t, self.cilium), [])
        n_marked = len(self.marked_frames(self.cilium))
        all_marked = len({t for (t, _), v in self.ann.items() if len(v) >= 2})
        lines = [f"{self.name}: FRAME BY FRAME - on every frame click along each cilium, BASE first then to the TIP",
                 f"frame {self.t + self.f0} ({self.t + 1}/{self.T})  step {STEPS[self.step_i]}  "
                 f"{'playing' if self.playing else 'paused'}   cilium #{self.cilium + 1}: "
                 f"{len(here)} points here, {n_marked} frames marked   (frames with any mark: {all_marked})",
                 "click add / drag move  R-click delete  Z undo  X clear cilium here  N new cilium  TAB next cilium",
                 "<-/-> frame  [ ] step size  SPACE play  G ghost  M motion  ENTER analyse  ESC save+quit"]
        for i, line in enumerate(lines):
            cv2.putText(img, line, (8, 18 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return img

    # ---------------- window loop ----------------
    def run(self):
        """Returns (points, accepted)."""
        win = "Frame-by-frame tracking - cilia tracking"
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
                self.maybe_autosave()
        finally:
            cv2.destroyWindow(win)
            for _ in range(5):
                cv2.waitKey(1)
        return self.points(), result == "accept"


def annotate(path, crop, iter_frames, start_frame=0, max_frames=None, initial=None, autosave=None):
    """Open the frame-by-frame window on the cropped video. Returns (points, accepted)."""
    x, y, w, h = crop
    frames = np.array([g[y:y + h, x:x + w] for g in iter_frames(path, start_frame, max_frames)])
    std = frames[:300].astype(np.float32).std(axis=0)
    lo, hi = np.percentile(std, [1, 99.7])
    motion = np.clip((std - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return FrameAnnotator(frames, (x, y), start_frame, motion, name=path.name, initial=initial,
                          autosave=autosave).run()
