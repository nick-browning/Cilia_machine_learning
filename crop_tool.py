"""
Interactive crop step: the user marks the area of cilia to analyse before tracking.

Many HSVM recordings show the whole microscope field, with the beating cilia in a
thin band along the epithelial edge. The window opens on the first frame with a
motion heat-map available (beating cilia light up), so the band is easy to find.

  Step 1: select     drag a box around the cilia
                     Z zooms the view into the box you drew (draw again, precisely);
                     X zooms back out. M toggles the motion heat-map, F selects the full
                     frame, R clears, the "frame" slider scrubs through the video start
  Step 2: confirm    the crop plays back zoomed in and looping, so you can check it
                     really contains beating cilia
                     ENTER = track this crop, R = redraw, ESC = skip this video

Crops are saved in crops.csv (see cilia_tracking.py) and pre-drawn next time.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

KEY_ENTER = (10, 13)
KEY_SPACE = 32
KEY_ESC = 27
KEY_BACK = (8, 127)
MIN_SIZE_PX = 16          # smallest crop accepted (each side)
PREVIEW_FRAMES = 300      # frames used for the motion heat-map
CONFIRM_FRAMES = 250      # frames looped in the confirm view


def load_preview(frames_iter, n_keep: int = 60):
    """From the first PREVIEW_FRAMES frames: keep ~n_keep evenly spaced frames for
    scrubbing and build a temporal-std motion map (bright = moving)."""
    keep, s1, s2, n = [], None, None, 0
    for g in frames_iter:
        f = g.astype(np.float32)
        if s1 is None:
            s1, s2 = np.zeros_like(f), np.zeros_like(f)
        s1 += f
        s2 += f * f
        if n % max(1, PREVIEW_FRAMES // n_keep) == 0:
            keep.append(g)
        n += 1
        if n >= PREVIEW_FRAMES:
            break
    if n == 0:
        raise IOError("no frames could be read")
    std = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0))
    lo, hi = np.percentile(std, [1, 99.7])
    motion = np.clip((std - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return keep, motion


def _text(img, lines, org=(10, 22), scale=0.55, color=(255, 255, 255)):
    """Readable text with a dark band behind it."""
    lh = int(26 * scale / 0.55)
    h = lh * len(lines) + 8
    band = img[: org[1] - 16 + h].copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], org[1] - 16 + h), (0, 0, 0), -1)
    img[: band.shape[0]] = cv2.addWeighted(band, 0.35, img[: band.shape[0]], 0.65, 0)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (org[0], org[1] + i * lh), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, 1, cv2.LINE_AA)


class CropSelector:
    """Mouse/keyboard crop selection. Pure state + rendering, so it can be driven
    without a window (tests) or by run() with an OpenCV window."""

    def __init__(self, preview_frames, motion, name="", um_per_px=0.2, initial=None,
                 max_display=(1280, 820), confirm_loader=None):
        self.frames = preview_frames
        self.motion = motion
        self.name = name
        self.cal = um_per_px
        self.H, self.W = preview_frames[0].shape
        self.max_display = max_display
        self.set_view((0, 0, self.W, self.H))
        self.rect = self._clip(initial) if initial else None
        self.from_saved = initial is not None
        self.drag = None
        self.show_motion = False
        self.frame_idx = 0
        self.mode = "select"
        self.confirm_loader = confirm_loader      # rect -> list of cropped frames
        self.confirm_frames = None
        self.play = 0

    def set_view(self, view):
        """Part of the frame shown in the window (x, y, w, h), scaled to fit."""
        self.view = self._clip(view) if hasattr(self, "W") else view
        vx, vy, vw, vh = self.view
        self.scale = min(self.max_display[0] / vw, self.max_display[1] / vh, 8.0)
        self.disp_size = (int(round(vw * self.scale)), int(round(vh * self.scale)))

    def zoom_to_rect(self):
        if not self.rect:
            return
        x, y, w, h = self.rect
        m = max(w, h) // 2 + 10                       # keep some context around the box
        self.set_view((x - m, y - m, w + 2 * m, h + 2 * m))

    # ---------------- geometry ----------------
    def _clip(self, r):
        x, y, w, h = (int(round(v)) for v in r)
        x, y = max(0, min(x, self.W - 1)), max(0, min(y, self.H - 1))
        w, h = max(1, min(w, self.W - x)), max(1, min(h, self.H - y))
        return x, y, w, h

    def _to_full(self, px, py):
        return self.view[0] + px / self.scale, self.view[1] + py / self.scale

    # ---------------- input ----------------
    def on_mouse(self, event, x, y, flags=0, param=None):
        if self.mode != "select":
            return
        fx, fy = self._to_full(x, y)
        fx, fy = min(max(fx, 0), self.W), min(max(fy, 0), self.H)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = (fx, fy)
            self.rect = None
            self.from_saved = False
        elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            self._set_drag_rect(fx, fy)
        elif event == cv2.EVENT_LBUTTONUP and self.drag is not None:
            self._set_drag_rect(fx, fy)
            self.drag = None
            if self.rect and (self.rect[2] < MIN_SIZE_PX or self.rect[3] < MIN_SIZE_PX):
                self.rect = None

    def _set_drag_rect(self, fx, fy):
        x0, y0 = self.drag
        self.rect = self._clip((min(x0, fx), min(y0, fy), abs(fx - x0), abs(fy - y0)))

    def handle_key(self, k):
        """Returns 'accept', 'cancel' or None."""
        if k < 0:
            return None
        k &= 0xFF
        if self.mode == "select":
            if k in KEY_ENTER or k == KEY_SPACE:
                if self.rect:
                    self.mode = "confirm"
                    self.play = 0
                    self.confirm_frames = (self.confirm_loader(self.rect) if self.confirm_loader
                                           else [f[self.rect[1]:self.rect[1] + self.rect[3],
                                                   self.rect[0]:self.rect[0] + self.rect[2]]
                                                 for f in self.frames])
            elif k in (ord("m"), ord("M")):
                self.show_motion = not self.show_motion
            elif k in (ord("r"), ord("R")):
                self.rect = None
                self.from_saved = False
            elif k in (ord("f"), ord("F")):
                self.rect = (0, 0, self.W, self.H)
            elif k in (ord("z"), ord("Z")):
                self.zoom_to_rect()
            elif k in (ord("x"), ord("X")):
                self.set_view((0, 0, self.W, self.H))
            elif k in (KEY_ESC, ord("q"), ord("Q")):
                return "cancel"
        else:
            if k in KEY_ENTER or k == KEY_SPACE:
                return "accept"
            if k in (ord("r"), ord("R")) or k in KEY_BACK:
                self.mode = "select"
            elif k in (KEY_ESC, ord("q"), ord("Q")):
                return "cancel"
        return None

    # ---------------- drawing ----------------
    def render(self):
        return self._render_select() if self.mode == "select" else self._render_confirm()

    def _render_select(self):
        vx, vy, vw, vh = self.view
        g = self.frames[self.frame_idx][vy:vy + vh, vx:vx + vw]
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        if self.show_motion:
            heat = cv2.applyColorMap(self.motion[vy:vy + vh, vx:vx + vw], cv2.COLORMAP_INFERNO)
            img = cv2.addWeighted(img, 0.45, heat, 0.55, 0)
        img = cv2.resize(img, self.disp_size, interpolation=cv2.INTER_AREA if self.scale < 1
                         else cv2.INTER_NEAREST)
        if self.rect:
            x, y, w, h = self.rect
            p0 = (int((x - vx) * self.scale), int((y - vy) * self.scale))
            p1 = (int((x + w - vx) * self.scale), int((y + h - vy) * self.scale))
            # dim everything outside the crop
            dim = (img * 0.45).astype(np.uint8)
            c0 = (max(p0[0], 0), max(p0[1], 0))
            dim[c0[1]:max(p1[1], 0), c0[0]:max(p1[0], 0)] = img[c0[1]:max(p1[1], 0), c0[0]:max(p1[0], 0)]
            img = dim
            cv2.rectangle(img, p0, p1, (0, 200, 255), 2)
            size = f"crop x={x} y={y}  {w} x {h} px = {w * self.cal:.1f} x {h * self.cal:.1f} um"
            if self.from_saved:
                size += "   (saved crop)"
        else:
            size = "no crop yet"
        zoom = "" if self.view == (0, 0, self.W, self.H) else f"   [zoomed x{self.scale:.1f}, X = zoom out]"
        _text(img, [f"{self.name}: drag a box around the beating cilia" + zoom,
                    "ENTER accept   Z zoom into box   M motion map " + ("[on]" if self.show_motion else "[off]")
                    + "   F full frame   R clear   ESC skip",
                    size])
        return img

    def _render_confirm(self):
        fr = self.confirm_frames[self.play % len(self.confirm_frames)]
        h, w = fr.shape
        mw, mh = self.max_display
        k = max(1.0, min(mw / w, (mh - 80) / h, 8.0))
        img = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR), (int(w * k), int(h * k)),
                         interpolation=cv2.INTER_CUBIC)
        if img.shape[1] < 640:  # make room for the instructions
            pad = np.zeros((img.shape[0], 640 - img.shape[1], 3), np.uint8)
            img = np.hstack([img, pad])
        img = np.vstack([np.zeros((80, img.shape[1], 3), np.uint8), img])
        _text(img, [f"Check the crop ({w} x {h} px, zoom x{k:.1f}, looping first "
                    f"{len(self.confirm_frames)} frames)",
                    "Does it contain the beating cilia?",
                    "ENTER track this crop   R redraw   ESC skip video"])
        return img

    # ---------------- window loop ----------------
    def run(self):
        win = "Crop the cilia - cilia tracking"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)
        if len(self.frames) > 1:
            cv2.createTrackbar("frame", win, 0, len(self.frames) - 1,
                               lambda v: setattr(self, "frame_idx", v))
        result = None
        try:
            while result is None:
                cv2.imshow(win, self.render())
                k = cv2.waitKey(30)
                if self.mode == "confirm":
                    self.play += 1
                result = self.handle_key(k)
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    result = "cancel"   # window closed with the mouse
        finally:
            cv2.destroyWindow(win)
            for _ in range(5):          # macOS needs a few event-loop turns to close it
                cv2.waitKey(1)
        return self.rect if result == "accept" else None


def select_crop(path: Path, iter_frames, um_per_px: float, initial=None):
    """Open the crop window for one video. Returns (x, y, w, h) or None if skipped.
    iter_frames(path, start, max_frames) must yield greyscale uint8 frames."""
    keep, motion = load_preview(iter_frames(path, 0, PREVIEW_FRAMES))

    def confirm_loader(rect):
        x, y, w, h = rect
        return [g[y:y + h, x:x + w].copy() for g in iter_frames(path, 0, CONFIRM_FRAMES)]

    sel = CropSelector(keep, motion, name=path.name, um_per_px=um_per_px, initial=initial,
                       confirm_loader=confirm_loader)
    return sel.run()
