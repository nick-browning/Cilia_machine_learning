"""
Review window: play the tracked video with every tracking point drawn on the real
footage, so you can check by eye that the points stay on the cilia.

Opens automatically after tracking a single video, or on existing results with
    .venv/bin/python cilia_tracking.py --video videos/X.mp4 --review

Controls
  SPACE        play / pause
  LEFT/RIGHT   step one frame back / forward (also A / D, or , / .)
  UP/DOWN      faster / slower playback
  slider       jump to any frame
  P            hide / show the points (to see the cilia underneath)
  T            motion trails on / off
  U            show only reliable positions (filled dots = reliable, rings = unreliable)
  S            side by side: plain video next to the tracked one
  C            drift-corrected (default) vs raw tracked positions
  click        select the nearest point: its whole path is drawn, details shown at the
               top; click empty space to deselect
  Q / ESC      close
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

KEYS_LEFT = {63234, 2424832, 65361, ord("a"), ord("A"), ord(",")}
KEYS_RIGHT = {63235, 2555904, 65363, ord("d"), ord("D"), ord(".")}
KEYS_UP = {63232, 2490368, 65362}
KEYS_DOWN = {63233, 2621440, 65364}
PLAY_RATES = [2, 5, 10, 15, 30, 60, 120]     # display frames per second
HEADER_H = 58
VIEW_MARGIN = 8                              # px of context around the crop


def point_colours(seeds: np.ndarray) -> np.ndarray:
    """Colour by position along the longer axis (neighbours share hues), BGR uint8."""
    if len(seeds) == 0:
        return np.zeros((0, 3), np.uint8)
    ax = 0 if np.ptp(seeds[:, 0]) >= np.ptp(seeds[:, 1]) else 1
    v = seeds[:, ax] - seeds[:, ax].min()
    v = (255 * v / max(v.max(), 1)).astype(np.uint8)
    return cv2.applyColorMap(v.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)


class TrackViewer:
    """State + rendering for the review window (window-free, so it can be tested)."""

    def __init__(self, frames, xy, xy_raw, valid, seeds, fps, title="", start_frame=0,
                 um_per_px=0.2, max_display=(1400, 860), cilium_id=None, point_index=None):
        self.frames = frames                      # (T, h, w) uint8, view region
        self.xy = xy                              # (T, N, 2) view coordinates
        self.xy_raw = xy_raw
        self.valid = valid
        self.T, self.N = xy.shape[:2]
        self.fps = fps
        self.cal = um_per_px
        self.title = title
        self.start_frame = start_frame
        self.max_display = max_display
        if cilium_id is not None:   # manual selection: colour per cilium, points joined base -> tip
            from point_tool import cilium_colours
            cc = cilium_colours(int(cilium_id.max()) + 1)
            self.cols = [cc[c] for c in cilium_id]
            self.chains = [np.flatnonzero(cilium_id == c)[np.argsort(point_index[cilium_id == c])]
                           for c in range(int(cilium_id.max()) + 1)]
        else:
            self.cols = [tuple(int(c) for c in col) for col in point_colours(np.nan_to_num(seeds))]
            self.chains = []
        self.rel_frac = valid.mean(axis=0) if self.N else np.zeros(0)
        self.t = 0
        self.playing = True
        self.rate_i = PLAY_RATES.index(30)
        self.show_points = True
        self.show_trails = True
        self.reliable_only = False
        self.use_raw = False
        self.side = False
        self.selected = None
        self.tail = 15
        self._set_scale()

    # ---------------- geometry ----------------
    def _set_scale(self):
        h, w = self.frames.shape[1:]
        panels = 2 if self.side else 1
        self.k = max(1.0, min(self.max_display[0] / (w * panels),
                              (self.max_display[1] - HEADER_H) / h, 12.0))
        self.size = (int(round(w * self.k)), int(round(h * self.k)))

    def _disp(self, p):
        """View coordinates -> display pixel coordinates (x4 for cv2 shift=2 drawing)."""
        return np.round(((p + 0.5) * self.k - 0.5) * 4).astype(np.int32)

    @property
    def pos(self):
        return self.xy_raw if self.use_raw else self.xy

    # ---------------- input ----------------
    def on_mouse(self, event, x, y, flags=0, param=None):
        if event != cv2.EVENT_LBUTTONDOWN or self.N == 0:
            return
        y -= HEADER_H
        if self.side:
            x -= self.size[0]                 # clicks on the left (plain) panel map too
            if x < 0:
                x += self.size[0]
        p = (np.array([x, y], float) + 0.5) / self.k - 0.5
        d = np.sqrt(((self.pos[self.t] - p) ** 2).sum(axis=1))
        d = np.where(np.isfinite(d), d, np.inf)       # frame-by-frame: points without a position
        j = int(np.argmin(d))
        self.selected = j if d[j] * self.k <= 12 else None

    def step(self, n):
        self.t = int(np.clip(self.t + n, 0, self.T - 1))

    def handle_key(self, k):
        """Returns 'quit' or None."""
        if k < 0:
            return None
        kk = k & 0xFF
        if k in KEYS_LEFT:
            self.playing = False
            self.step(-1)
        elif k in KEYS_RIGHT:
            self.playing = False
            self.step(1)
        elif k in KEYS_UP:
            self.rate_i = min(self.rate_i + 1, len(PLAY_RATES) - 1)
        elif k in KEYS_DOWN:
            self.rate_i = max(self.rate_i - 1, 0)
        elif kk == 32:
            self.playing = not self.playing
        elif kk in (ord("p"), ord("P")):
            self.show_points = not self.show_points
        elif kk in (ord("t"), ord("T")):
            self.show_trails = not self.show_trails
        elif kk in (ord("u"), ord("U")):
            self.reliable_only = not self.reliable_only
        elif kk in (ord("c"), ord("C")):
            self.use_raw = not self.use_raw
        elif kk in (ord("s"), ord("S")):
            self.side = not self.side
            self._set_scale()
        elif kk in (27, ord("q"), ord("Q")):
            return "quit"
        return None

    def tick(self):
        """Advance one frame when playing (loops at the end)."""
        if self.playing:
            self.t = (self.t + 1) % self.T

    # ---------------- drawing ----------------
    def _base(self):
        g = cv2.resize(self.frames[self.t], self.size, interpolation=cv2.INTER_CUBIC)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    def _draw_points(self, img):
        t, pos, valid = self.t, self.pos, self.valid
        r = int(max(2, min(4, self.k / 2)) * 4)
        t0 = max(0, t - self.tail)
        seg_pos = pos[max(0, t0):t + 1]
        fin = np.isfinite(seg_pos).all(axis=2)                    # (L, N); frame-by-frame has gaps
        P = self._disp(np.nan_to_num(seg_pos))                    # (L, N, 2)
        for idx in self.chains:
            if len(idx) > 1 and fin[-1, idx].all():
                cv2.polylines(img, [np.ascontiguousarray(P[-1, idx])], False, self.cols[idx[0]], 2,
                              cv2.LINE_AA, shift=2)                  # the cilium, base -> tip
        for j in range(self.N):
            if not fin[-1, j]:
                continue
            ok = valid[t, j]
            if not ok and self.reliable_only:
                continue
            if self.show_trails:
                seg = np.ascontiguousarray(P[fin[:, j], j])
                if len(seg) > 1:
                    cv2.polylines(img, [seg], False, self.cols[j], 1, cv2.LINE_AA, shift=2)
            # filled = reliable position, ring = flagged unreliable (same colour, so the point
            # can still be followed)
            cv2.circle(img, tuple(P[-1, j]), r, self.cols[j], -1 if ok else 2, cv2.LINE_AA, shift=2)
        if self.selected is not None:
            j = self.selected
            okp = np.isfinite(pos[:, j]).all(axis=1)
            path = self._disp(np.nan_to_num(pos[:, j]))
            cv2.polylines(img, [np.ascontiguousarray(path[okp])], False, (255, 255, 255), 1,
                          cv2.LINE_AA, shift=2)
            if okp[t]:
                cv2.circle(img, tuple(path[t]), r + 12, (255, 255, 255), 2, cv2.LINE_AA, shift=2)
                cv2.circle(img, tuple(path[t]), r, self.cols[j], -1 if valid[t, j] else 2,
                           cv2.LINE_AA, shift=2)

    def render(self):
        img = self._base()
        if self.show_points and self.N:
            self._draw_points(img)
        if self.side:
            img = np.hstack([self._base(), img])
        hdr = np.zeros((HEADER_H, img.shape[1], 3), np.uint8)
        t_ms = 1000 * self.t / self.fps
        line1 = (f"{self.title}   frame {self.t + self.start_frame} ({self.t + 1}/{self.T})   "
                 f"t = {t_ms:.1f} ms   {'playing' if self.playing else 'PAUSED'} "
                 f"{PLAY_RATES[self.rate_i]} fps ({self.fps / PLAY_RATES[self.rate_i]:.0f}x slow)   "
                 f"{'RAW' if self.use_raw else 'drift-corrected'}"
                 f"{'   reliable only' if self.reliable_only else ''}")
        if self.selected is not None:
            j = self.selected
            line2 = (f"point {j}: reliable in {100 * self.rel_frac[j]:.0f}% of frames, "
                     f"{'reliable' if self.valid[self.t, j] else 'UNRELIABLE'} now   "
                     f"(click empty space to deselect)")
        else:
            line2 = ("SPACE play/pause  <-/-> step  up/down speed  P points  T trails  "
                     "U reliable only  S side-by-side  C raw  click = follow a point  Q close")
        for i, line in enumerate((line1, line2)):
            cv2.putText(hdr, line, (8, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([hdr, img])

    # ---------------- window loop ----------------
    def run(self):
        win = f"Review tracking - {self.title}"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)
        state = {"last": -1}

        def on_slider(v):
            if v != state["last"]:
                self.t = v
                self.playing = False

        cv2.createTrackbar("frame", win, 0, max(self.T - 1, 1), on_slider)
        try:
            while True:
                cv2.imshow(win, self.render())
                if state["last"] != self.t:
                    state["last"] = self.t
                    cv2.setTrackbarPos("frame", win, self.t)
                k = cv2.waitKeyEx(max(1, int(1000 / PLAY_RATES[self.rate_i])))
                if self.handle_key(k) == "quit":
                    break
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                self.tick()
        finally:
            cv2.destroyWindow(win)
            for _ in range(5):
                cv2.waitKey(1)


def load_viewer(video: Path, results_dir: Path, iter_frames) -> TrackViewer:
    """Build a viewer from a video and its results folder (tracks.npz)."""
    d = np.load(results_dir / "tracks.npz")
    xy, valid = d["xy_px"].astype(np.float64), d["valid"]
    xy_raw = d["xy_raw_px"].astype(np.float64) if "xy_raw_px" in d else xy
    frame_nums = d["frame"]
    x, y, w, h = (int(v) for v in d["crop"])
    T = len(frame_nums)
    frames = []
    for g in iter_frames(video, int(frame_nums[0]), T):
        H, W = g.shape
        vx0, vy0 = max(0, x - VIEW_MARGIN), max(0, y - VIEW_MARGIN)
        vx1, vy1 = min(W, x + w + VIEW_MARGIN), min(H, y + h + VIEW_MARGIN)
        frames.append(g[vy0:vy1, vx0:vx1])
    if len(frames) != T:
        raise IOError(f"{video.name}: read {len(frames)} frames, tracks have {T}")
    off = np.array([vx0, vy0], float)
    return TrackViewer(np.array(frames), xy - off, xy_raw - off, valid, d["seed_px"] - off,
                       float(d["fps"]), title=video.name, start_frame=int(frame_nums[0]),
                       um_per_px=float(d["um_per_px"]),
                       cilium_id=d["cilium_id"] if "cilium_id" in d else None,
                       point_index=d["point_index"] if "point_index" in d else None)


def review(video: Path, results_dir: Path, iter_frames) -> None:
    load_viewer(video, results_dir, iter_frames).run()
