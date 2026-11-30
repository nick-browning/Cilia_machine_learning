# Cilia_machine_learning

MCRI project to track cilia movement in healthy vs PCD (primary ciliary dyskinesia) patients,
as a tool to aid diagnosis.

This first stage **tracks cilia movement** in high-speed video microscopy (HSVM) of nasal
epithelium. You crop each video to the cilia, the cilia are tracked automatically (or from
points you click), and the result plays back with the tracked points drawn on the footage so
you can check it. Beat frequency, amplitude and the machine-learning model are later stages
that will build on these tracks.

> **Status:** tested on synthetic videos with known cilium positions. Not yet validated against
> manual measurements on patient videos.

## Setup

Requires Python 3.10 or later.

    git clone git@github.com:nick-browning/Cilia_machine_learning.git
    cd Cilia_machine_learning
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

Use `opencv-python`, not `opencv-python-headless`: the crop and review windows need a display.

Put videos in a `videos/` folder. Videos, results and any tables are git-ignored, because they
contain patient data. Never commit them.

## Running

    # one video: crop window -> automatic tracking -> review window
    .venv/bin/python cilia_tracking.py --video videos/X.mp4

    # every video in a folder (all crops are asked for first, then tracking runs unattended)
    .venv/bin/python cilia_tracking.py --video videos/

    # beat-frequency map, no tracking (FreQ-style; works on footage too poor to track)
    .venv/bin/python cilia_tracking.py --video videos/X.mp4 --method freQ     # or --method both

    # click the points to track yourself
    .venv/bin/python cilia_tracking.py --video videos/X.mp4 --manual-selection

    # look at existing results again
    .venv/bin/python cilia_tracking.py --video videos/X.mp4 --review

The same commands are available as VS Code run configurations (`.vscode/launch.json`).

Defaults: **500 fps** true frame rate and **0.20 µm/px**. The frame rate stored in HSVM files
is usually wrong, so set `--fps` and `--um-per-px` if your camera differs.

Other useful options:
- `--reuse-crop` uses the saved crop without opening the window;
- `--crop X Y W H` sets the crop on the command line;
- `--start-frame` / `--max-frames` analyse part of a video;
- `--no-review` skips the review window.

### 1. Crop
Drag a box around the beating cilia, then confirm on a zoomed, looping preview.
- **Z** zooms in so you can redraw the box precisely; **X** zooms out.
- **M** shows a motion heat-map, where beating cilia light up.

Crops are saved to `crops.csv` and pre-drawn next time.

### 2a. Automatic tracking
Inside the crop, cilia are found as areas that both change in brightness and genuinely move.
This keeps the shimmering cell body out. Points are placed along cilium centrelines and
tracked with DIS optical flow:
- each frame is tracked from a similar earlier frame, which limits drift;
- points are snapped back onto the cilium after each step;
- slow drift is removed;
- each position is flagged as reliable or not.

### 2b. Manual selection (`--manual-selection`)
Click points along each cilium, **base first, then towards the tip**.
- **N** starts the next cilium; **Z** undoes; right-click deletes.
- **ENTER** tracks the points.

Points are saved to `manual_points.csv`. Choose the tracker with `--manual-method`:
- `dis` (default): DIS optical flow, as in automatic tracking. Recommended.
- `farneback`: Farneback optical flow frame to frame, the method of the original Colab
  script. Kept for comparison. It drifts noticeably on longer clips.
- `frame-by-frame`: no tracker. You mark every cilium on every frame yourself, as in
  Chioccioli et al. 2019 (bioRxiv 614966). Slow, but free of tracking drift, so it is the
  reference to compare the trackers against. See 2c.

### 2c. Frame by frame (`--manual-method frame-by-frame`)
On each frame, click points along each cilium, base first. About 7 points per cilium is enough.
Then press **→** to move to the next frame.
- Drag a point to move it; right-click deletes; **Z** undoes; **X** clears the cilium on this frame.
- **N** starts the next cilium; **TAB** switches between cilia.
- **[** / **]** change the frame step. Frames you skip are filled by linear interpolation and
  flagged as not marked. Gaps longer than 10 frames are left empty.
- **G** shows each cilium as marked on the previous frame, as a faint guide.
- **ENTER** analyses; **ESC** saves and quits. Run the same command again to carry on.

On each frame the clicks are fitted with two 4th-degree polynomials, x(s) and y(s), in
distance along the cilium. Each fitted cilium is resampled at 7 points evenly spaced from base
to tip. Marks are saved to `manual_points_frame_by_frame.csv` while you work.
`--start-frame` and `--max-frames` choose which frames the window shows.

### 2d. Beat-frequency map (`--method freQ`)
Like the FreQ ImageJ plugin: when a cilium sweeps over a pixel, that pixel's brightness
oscillates at the beat frequency, so a Fourier spectrum of every pixel gives a CBF map without
following any cilium. This needs only a periodic brightness change, so it works on faint,
blurry footage that point tracking struggles with. It also gives:
- the beating (active) area;
- the spread of CBF across the field and over time;
- the metachronal wave's wavelength and direction, from the phase map.

It measures frequency and coordination, not beat shape or amplitude; many PCD types beat at
a normal rate, so it complements tracking rather than replacing it. A frequency needs at least
3 cycles in the clip to be measured, so a 0.6 s clip reads nothing below 5 Hz.

### 3. Review
The footage plays enlarged with every tracked point drawn on it.
- **SPACE** play/pause; **←/→** step one frame.
- **S** shows the plain video side by side with the tracked one.
- **P** hides points; **U** shows only reliable positions.
- **Click** a point to follow its whole path.

## Output (`results/<video>/`)

| File | Contents |
|---|---|
| `tracks.csv` / `tracks.npz` | Position of every point in every frame (px and µm), with a reliability flag |
| `points.csv` | Per point: excursion (µm), speed (µm/s), direction of motion |
| `cilia.csv`, `per_frame.csv` | Manual selection only: per-cilium tip summary and per-frame motion |
| `clicks.csv` | Frame by frame only: every click, by cilium and frame |
| `tracking_overlay.mp4` | Slow-motion video of the crop with tracked points and trails |
| `tracking_overview.png` | Summary figure |
| `summary.json` | Summary numbers and every setting used |

Beat-frequency maps go to `results/<video>/freq/`: `freq_overview.png` (CBF, SNR and phase
maps, spectrum, CBF histogram and CBF over time), `freq_map.npz` (the maps) and
`freq_summary.json`.

Manual-selection results go to `results/<video>/manual_dis/`, `manual_farneback/` or
`manual_frame_by_frame/`.

## Repository contents

| Path | What |
|---|---|
| `cilia_tracking.py` | Main program (command line, settings, tracking) |
| `crop_tool.py` | Crop window |
| `point_tool.py` | Point-selection window for manual selection |
| `frame_tool.py` | Frame-by-frame marking window and the per-frame cilium fit |
| `review_tool.py` | Review window |
| `freq_map.py` | Beat-frequency map from per-pixel intensity spectra (`--method freQ`) |
| `legacy/` | The original Google Colab script and an earlier beat-frequency/amplitude pipeline, kept for reference |

All tunable parameters are in the `Settings` class in `cilia_tracking.py`, with a comment on
each.
