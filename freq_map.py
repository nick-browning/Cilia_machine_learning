"""
FreQ-style beat-frequency mapping: per-pixel intensity spectra, no tracking.

When a cilium sweeps over a pixel, that pixel's brightness oscillates at the ciliary beat
frequency (CBF). A Fourier spectrum of every pixel's intensity over time therefore gives a
CBF map without ever identifying an individual cilium (FreQ, J. N. Hansen et al., an
ImageJ/Fiji plugin). This works on faint, blurry footage where point tracking fails,
because it only needs a periodic brightness change.

On top of FreQ's frequency map this also gives:
  * subharmonic correction: a pixel that a cilium crosses twice per beat oscillates at
    2 x CBF; if there is a comparable peak at half the frequency, that is taken instead;
  * a beating mask (spectral peak clearly above the noise floor, inside the moving area),
    so the active (motile) area fraction and "no beating" for immotile fields;
  * a phase map at the field's CBF: the metachronal wave direction and wavelength, and
    how coherent the phase is locally (coordination), still without tracking;
  * CBF over time (sliding windows), so beat-to-beat variability.

Frequency alone does not separate most PCD from controls (many genotypes beat at a normal
rate), so this complements the tracking in cilia_tracking.py rather than replacing it.

Entry point: analyse(frames, region, moving, s) -> dict of maps + summary; save(...) writes
freq_map.npz, freq_summary.json and freq_overview.png. cilia_tracking.analyse_freq() wraps it
(run with --method freQ).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, signal


# =============================================================================
# Spectra
# =============================================================================
def _nfft(n: int, fps: float, df: float) -> int:
    """FFT length giving a frequency grid of about df Hz (zero padding), at least n."""
    return int(max(n, 2 ** math.ceil(math.log2(fps / df))))


def pixel_spectra(v: np.ndarray, fps: float, nperseg: int, nfft: int, band, chunk: int = 1024):
    """Welch PSD of each column of v (T, P) restricted to band (lo, hi) Hz.
    Returns freqs (F,) and psd (F, P) float32. Columns are done in chunks to bound memory."""
    T, P = v.shape
    freqs = np.fft.rfftfreq(nfft, 1 / fps)
    keep = (freqs >= band[0]) & (freqs <= band[1])
    out = np.empty((int(keep.sum()), P), np.float32)
    for i in range(0, P, chunk):
        _, p = signal.welch(v[:, i:i + chunk], fs=fps, window="hann", nperseg=nperseg,
                            noverlap=nperseg // 2, nfft=nfft, detrend="linear", axis=0)
        out[:, i:i + chunk] = p[keep]
    return freqs[keep], out


def _window_peak(psd: np.ndarray, freqs: np.ndarray, centre: np.ndarray, half: np.ndarray):
    """Per column, the largest PSD value and its frequency within centre +- half (Hz)."""
    inside = np.abs(freqs[:, None] - centre[None]) <= half[None]
    masked = np.where(inside, psd, -np.inf)
    k = np.argmax(masked, axis=0)
    cols = np.arange(psd.shape[1])
    val = masked[k, cols]
    return np.where(np.isfinite(val), val, 0.0), freqs[k]


def peak_with_subharmonic(psd: np.ndarray, freqs: np.ndarray, ratio: float, res: float,
                          max_order: int = 4):
    """Per column: peak frequency, peak power and SNR (peak / median band power). Sharp
    intensity changes (a cilium crossing a pixel, often twice per beat) put the strongest
    peak on a harmonic n x CBF. So for n = 2..max_order, if a peak of at least `ratio` x the
    main peak's power sits at f / n, the lowest such frequency is taken."""
    k = np.argmax(psd, axis=0)
    cols = np.arange(psd.shape[1])
    f_main = freqs[k].astype(np.float64)
    pw_main = psd[k, cols].astype(np.float64)
    f, pw = f_main.copy(), pw_main.copy()
    use_sub = np.zeros(len(f), bool)
    for n in range(2, max_order + 1):
        cand = f_main / n
        tol = np.maximum(1.5 * res, 0.06 * cand)
        sub_pw, sub_f = _window_peak(psd, freqs, cand, tol)
        ok = (cand - tol >= freqs[0]) & (sub_pw >= ratio * pw_main)
        f = np.where(ok, sub_f, f)          # later (higher n) = lower frequency wins
        pw = np.where(ok, sub_pw, pw)
        use_sub |= ok
    floor = np.median(psd, axis=0).astype(np.float64)
    snr = pw / np.maximum(floor, 1e-12)
    return f, pw, snr, use_sub


def local_harmonic_fix(psd, freqs, f_px, beating, sigma_px, ratio, res, max_order=4):
    """A pixel that a cilium crosses twice per beat really does flicker at 2 x CBF, with
    almost no power at the CBF, so no per-pixel test can recover it. Here each pixel is
    compared with its neighbourhood instead: the power-averaged spectrum of nearby beating
    pixels (Gaussian, sigma_px) gives a local CBF; a pixel at an integer multiple n = 2..4 of
    it is assigned f / n. A neighbouring region truly beating at another rate keeps its own
    frequency, because it has its own neighbourhood. Returns corrected f and the fixed mask."""
    h, w = beating.shape
    F = len(freqs)
    bflat = beating.ravel()
    pn = psd / np.maximum(psd.sum(axis=0, keepdims=True), 1e-12) * bflat[None]
    pn = ndimage.gaussian_filter(pn.reshape(F, h, w), sigma=(0, sigma_px, sigma_px)).reshape(F, -1)
    den = ndimage.gaussian_filter(beating.astype(np.float32), sigma_px).ravel()
    idx = np.flatnonzero(bflat)
    loc = pn[:, idx] / np.maximum(den[idx], 1e-6)[None]
    f_ref = np.concatenate([peak_with_subharmonic(loc[:, i:i + 4096], freqs, ratio, res)[0]
                            for i in range(0, len(idx), 4096)])
    f = f_px[idx]
    n = np.round(f / f_ref)
    fix = (n >= 2) & (n <= max_order) & (np.abs(f - n * f_ref) <= np.maximum(1.5 * res, 0.06 * f))
    out = f_px.copy()
    out[idx[fix]] = f[fix] / n[fix]
    fixed = np.zeros(len(f_px), bool)
    fixed[idx[fix]] = True
    return out, fixed


def field_frequency(mean_psd: np.ndarray, freqs: np.ndarray, ratio: float, res: float,
                    max_order: int = 4) -> float:
    """Dominant frequency of a (power-averaged) spectrum: its most prominent interior peak
    (a slowly decaying drift / debris background has its maximum at the band edge, which is
    not a periodicity), then the same subharmonic check as for pixels."""
    pk, props = signal.find_peaks(mean_psd, prominence=0)
    if not len(pk):
        return float(freqs[int(np.argmax(mean_psd))])
    k = int(pk[np.argmax(props["prominences"])])
    f, pw = float(freqs[k]), float(mean_psd[k])
    for n in range(2, max_order + 1):
        cand = f / n
        tol = max(1.5 * res, 0.06 * cand)
        if cand - tol < freqs[0]:
            break
        inside = np.abs(freqs - cand) <= tol
        j = np.flatnonzero(inside)[np.argmax(mean_psd[inside])]
        interior = 0 < j < len(freqs) - 1 and mean_psd[j] >= mean_psd[j - 1] and mean_psd[j] >= mean_psd[j + 1]
        if interior and mean_psd[j] >= ratio * mean_psd[k]:
            f, pw = float(freqs[j]), float(mean_psd[j])
    return f


def spectral_peaks(mean_psd, freqs, f0, rel_height=0.25, res=0.5):
    """Peaks of the mean spectrum at least rel_height x the highest, excluding the field CBF
    and its harmonics / subharmonics. More than zero suggests several beat frequencies."""
    pk, _ = signal.find_peaks(mean_psd, height=rel_height * mean_psd.max())
    other = []
    for p in pk:
        fp = freqs[p]
        r = fp / f0
        near = min(abs(r - round(r)) * f0 if round(r) >= 1 else np.inf,
                   abs(1 / r - round(1 / r)) * fp if r < 1 and round(1 / r) >= 1 else np.inf)
        if near > max(2 * res, 0.08 * f0):
            other.append(float(fp))
    return other


def peak_fwhm(mean_psd, freqs, f0) -> float:
    """Full width at half maximum (Hz) of the mean-spectrum peak at f0: broad = irregular."""
    k = int(np.argmin(np.abs(freqs - f0)))
    half = mean_psd[k] / 2
    lo = k
    while lo > 0 and mean_psd[lo] > half:
        lo -= 1
    hi = k
    while hi < len(mean_psd) - 1 and mean_psd[hi] > half:
        hi += 1
    return float(freqs[hi] - freqs[lo])


# =============================================================================
# Phase map + metachronal wave
# =============================================================================
def phasors(v: np.ndarray, fps: float, f0: float) -> np.ndarray:
    """Complex Fourier amplitude of each column of v (T, P) at f0 (Hann window, linear detrend)."""
    T = len(v)
    d = signal.detrend(v, axis=0, type="linear")
    t = np.arange(T) / fps
    w = np.hanning(T) * np.exp(-2j * np.pi * f0 * t)
    return (w.astype(np.complex64) @ d.astype(np.float32)).astype(np.complex64)


def _plane_wave(u: np.ndarray, beating: np.ndarray, order: int, kmax: float):
    """Strongest plane wave in the unit-phasor map u ** order: wave vector k (rad/px, already
    divided by order) and strength |mean(u^order e^{-i order k.r})| over beating pixels."""
    v = np.where(beating, u, 0) ** order
    h, w = v.shape
    ny, nx = 8 * 2 ** math.ceil(math.log2(h)), 8 * 2 ** math.ceil(math.log2(w))
    U = np.fft.fft2(v, s=(ny, nx))
    ky = np.fft.fftfreq(ny)[:, None] * 2 * np.pi
    kx = np.fft.fftfreq(nx)[None, :] * 2 * np.pi
    P = np.abs(U) ** 2
    P[np.hypot(kx, ky) > order * kmax] = 0
    P[0, 0] = 0      # a uniform phase (no wave) is reported through synchrony, not as a peak
    iy, ix = np.unravel_index(int(np.argmax(P)), P.shape)
    k = np.array([kx[0, ix], ky[iy, 0]]) / order
    return k, float(np.abs(U[iy, ix]) / beating.sum())


def metachronal_wave(z: np.ndarray, beating: np.ndarray, um_per_px: float,
                     min_wavelength_um: float = 2.0):
    """Metachronal wave from the phasor map z (h, w) at the field CBF: the peak of the 2-D
    spatial spectrum of the unit phasors. For I ~ cos(wt + k.r) the FFT phase is k.r, and the
    wave travels along -k.

    Pixels either side of an isolated cilium can oscillate in antiphase (phase flips by pi
    across it); squaring the phasors removes such flips (doubling k). Both the plain and the
    squared map are tried and the one a single plane wave explains better is kept (on dense
    synthetic brushes the plain map wins; squaring confused the direction on low-amplitude
    beating).

    Returns dict: wavelength_um, direction_deg (direction of travel in the image: 0 = right,
    90 = down), strength (0-1, how much of the phasor map one plane wave explains),
    synchrony (|mean phasor|, 1 = whole field in phase), or None if < 50 beating pixels."""
    if beating.sum() < 50:
        return None
    u = z / np.maximum(np.abs(z), 1e-12)
    kmax = 2 * np.pi / (min_wavelength_um / um_per_px)
    (k, strength), order = max(((_plane_wave(u, beating, o, kmax), o) for o in (1, 2)),
                               key=lambda r: r[0][1])
    sync = float(np.abs(u[beating].mean()))
    kn = float(np.hypot(*k))
    if kn < 1e-9:
        return dict(wavelength_um=None, direction_deg=None, strength=strength, synchrony=sync,
                    order=order)
    travel = -k / kn
    return dict(wavelength_um=float(2 * np.pi / kn * um_per_px),
                direction_deg=float(np.degrees(np.arctan2(travel[1], travel[0])) % 360),
                strength=strength, synchrony=sync, order=order)


def local_phase_coherence(z: np.ndarray, beating: np.ndarray, sigma_px: float = 3.0) -> np.ndarray:
    """|local mean of squared unit phasors| (0-1) over beating pixels: 1 = neighbouring pixels
    beat in a fixed phase relation (after the plane-wave part is allowed for by the small
    window), 0 = no consistent phase. Squared so the antiphase either side of a cilium does
    not count as incoherent."""
    u = np.where(beating, z / np.maximum(np.abs(z), 1e-12), 0) ** 2
    num_r = ndimage.gaussian_filter(u.real.astype(np.float32), sigma_px)
    num_i = ndimage.gaussian_filter(u.imag.astype(np.float32), sigma_px)
    den = ndimage.gaussian_filter(beating.astype(np.float32), sigma_px)
    coh = np.hypot(num_r, num_i) / np.maximum(den, 1e-6)
    return np.where(beating, np.clip(coh, 0, 1), np.nan).astype(np.float32)


# =============================================================================
# Main analysis
# =============================================================================
def analyse(frames: np.ndarray, region, moving: np.ndarray | None, s, progress=True) -> dict:
    """frames (T, H, W) preprocessed greyscale; region (x, y, w, h) of the crop inside them;
    moving: optional moving-pixel mask (h, w) from cilia_tracking.detect_moving.
    s: cilia_tracking.Settings. Returns maps (h, w), spectra and a summary dict."""
    fps = s.true_fps
    x, y, w, h = region
    v = frames[:, y:y + h, x:x + w].astype(np.float32).reshape(len(frames), -1)
    T, P = v.shape
    nper = int(min(T, max(64, round(s.freq_window_s * fps))))
    nfft = _nfft(nper, fps, s.freq_grid_hz)
    res = fps / nper                                        # true resolution (Hz)
    # a peak needs >= freq_min_cycles full cycles in the window to be a measurable periodicity;
    # slower "peaks" in short clips are drift, mucus or debris
    f_lo = max(s.beat_min_hz, s.freq_min_cycles * fps / nper)
    band = (f_lo, s.beat_max_hz)
    if progress:
        print(f"  spectra: {P} pixels, window {nper} frames ({nper / fps:.2f} s, "
              f"resolution {res:.2f} Hz, grid {fps / nfft:.3f} Hz)")
    freqs, psd = pixel_spectra(v, fps, nper, nfft, band)
    parts = [peak_with_subharmonic(psd[:, i:i + 4096], freqs, s.freq_subharmonic_ratio, res)
             for i in range(0, P, 4096)]                    # chunks bound the memory
    f_px, pw_px, snr_px, sub_px = (np.concatenate(c) for c in zip(*parts))

    # strongest bin on the band's lower edge = a falling (drift) spectrum, not a peak
    edge = np.argmax(psd, axis=0) <= 1        # (an interior maximum, however near, is kept)
    beating = (snr_px >= s.freq_snr_min) & ~edge
    if moving is not None and s.freq_require_moving:
        beating &= moving.ravel()
    beating = beating.reshape(h, w)
    if beating.any():   # drop isolated pixels (noise peaks)
        lab, n = ndimage.label(beating)
        sizes = ndimage.sum(beating, lab, index=np.arange(1, n + 1))
        beating = np.isin(lab, 1 + np.flatnonzero(sizes >= s.freq_min_region_px))
    bflat = beating.ravel()
    nb = int(bflat.sum())
    if nb and s.freq_local_ref_sigma_px > 0:
        f_px, harm = local_harmonic_fix(psd, freqs, f_px, beating, s.freq_local_ref_sigma_px,
                                        s.freq_subharmonic_ratio, res)
        sub_px = sub_px | harm

    cbf = np.where(beating, f_px.reshape(h, w), np.nan).astype(np.float32)
    snr = snr_px.reshape(h, w).astype(np.float32)
    power = pw_px.reshape(h, w).astype(np.float32)

    sm = dict(n_frames=int(T), duration_s=round(T / fps, 4),
              spectral_window_frames=nper, spectral_resolution_hz=round(res, 3),
              lowest_measurable_hz=round(f_lo, 2),
              beating_pixels=nb, active_fraction_of_crop=round(nb / P, 4))
    out = dict(freqs=freqs, cbf_hz=cbf, snr=snr, power=power, beating=beating,
               subharmonic_used=sub_px.reshape(h, w) & beating)
    if nb == 0:
        sm.update(status="no beating detected")
        out.update(mean_psd=psd.mean(axis=1), phase=np.full((h, w), np.nan, np.float32),
                   coherence=np.full((h, w), np.nan, np.float32), summary=sm,
                   cbf_t=np.array([]), cbf_t_s=np.array([]))
        return out

    # field spectrum: power-averaged over beating pixels, each normalised so a few very
    # contrasty pixels do not dominate (FreQ's averaged spectrum)
    pb = psd[:, bflat] / np.maximum(psd[:, bflat].sum(axis=0, keepdims=True), 1e-12)
    mean_psd = pb.mean(axis=1)
    f0 = field_frequency(mean_psd, freqs, s.freq_subharmonic_ratio, res)
    fb = f_px[bflat]
    q = lambda a, p: round(float(np.percentile(a, p)), 3)  # noqa: E731

    # phase map + metachronal wave at the field CBF
    z = phasors(v, fps, f0).reshape(h, w)
    phase = np.where(beating, np.angle(z), np.nan).astype(np.float32)
    coh = local_phase_coherence(z, beating, s.freq_coherence_sigma_px)
    wave = metachronal_wave(z, beating, s.um_per_px)

    # CBF over time: power-averaged spectra of beating pixels in sliding windows
    cbf_t, cbf_ts = cbf_over_time(v[:, bflat], fps, f0, s)

    sm.update(
        status="beating detected",
        cbf_field_hz=round(f0, 3),
        cbf_median_hz=q(fb, 50), cbf_p25_hz=q(fb, 25), cbf_p75_hz=q(fb, 75),
        cbf_p5_hz=q(fb, 5), cbf_p95_hz=q(fb, 95),
        cbf_iqr_hz=round(q(fb, 75) - q(fb, 25), 3),
        cbf_mean_hz=round(float(fb.mean()), 3), cbf_sd_hz=round(float(fb.std()), 3),
        snr_median=round(float(np.median(snr_px[bflat])), 2),
        subharmonic_corrected_fraction=round(float(sub_px[bflat].mean()), 4),
        field_peak_fwhm_hz=round(peak_fwhm(mean_psd, freqs, f0), 3),
        other_spectral_peaks_hz=[round(f, 2) for f in spectral_peaks(mean_psd, freqs, f0, res=res)],
        phase_coherence_median=round(float(np.nanmedian(coh)), 4),
        metachronal_wavelength_um=_r(wave and wave["wavelength_um"], 2),
        metachronal_direction_deg=_r(wave and wave["direction_deg"], 1),
        metachronal_wave_strength=_r(wave and wave["strength"], 4),
        field_synchrony=_r(wave and wave["synchrony"], 4),
        cbf_over_time_sd_hz=round(float(np.nanstd(cbf_t)), 3) if len(cbf_t) > 1 else None,
        cbf_over_time_range_hz=(round(float(np.nanmax(cbf_t) - np.nanmin(cbf_t)), 3)
                                if len(cbf_t) > 1 else None),
    )
    out.update(mean_psd=mean_psd, phase=phase, coherence=coh, phasor=z.astype(np.complex64),
               cbf_t=cbf_t, cbf_t_s=cbf_ts, summary=sm)
    return out


def _r(v, nd):
    return None if v is None else round(float(v), nd)


def cbf_over_time(vb: np.ndarray, fps: float, f0: float, s, max_px: int = 3000):
    """Field CBF in sliding windows (centre times in s). Window = max(freq_time_window_s,
    3 beats), half overlap; up to max_px beating pixels are used."""
    T = len(vb)
    win = int(round(max(s.freq_time_window_s, 3.0 / max(f0, 1e-3)) * fps))
    if win * 1.5 > T:
        return np.array([]), np.array([])
    if vb.shape[1] > max_px:
        vb = vb[:, np.linspace(0, vb.shape[1] - 1, max_px).astype(int)]
    nfft = _nfft(win, fps, s.freq_grid_hz)
    res = fps / win
    band = (max(s.beat_min_hz, 0.5 * f0), min(s.beat_max_hz, 1.6 * f0))   # stay near the field CBF
    out, ts = [], []
    for a in range(0, T - win + 1, win // 2):
        seg = vb[a:a + win]
        freqs, p = pixel_spectra(seg, fps, win, nfft, band)
        p = p / np.maximum(p.sum(axis=0, keepdims=True), 1e-12)
        out.append(field_frequency(p.mean(axis=1), freqs, s.freq_subharmonic_ratio, res))
        ts.append((a + win / 2) / fps)
    return np.array(out), np.array(ts)


# =============================================================================
# Outputs
# =============================================================================
def save_overview(path, name, first, crop, raw_crop, res: dict, s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sm = res["summary"]
    cx, cy, cw, ch = crop
    h, w = res["beating"].shape
    extent = (-0.5, w - 0.5, h - 0.5, -0.5)
    fig, ax = plt.subplots(2, 4, figsize=(20, 9))
    if sm["status"] == "beating detected":
        title = (f"{name}  |  CBF {sm['cbf_field_hz']:.1f} Hz (pixel median {sm['cbf_median_hz']:.1f}, "
                 f"IQR {sm['cbf_p25_hz']:.1f}-{sm['cbf_p75_hz']:.1f})  |  active "
                 f"{100 * sm['active_fraction_of_crop']:.0f}% of crop")
    else:
        title = f"{name}  |  {sm['status']}"
    fig.suptitle(title, fontsize=12)

    a = ax[0, 0]
    a.imshow(first, cmap="gray")
    a.add_patch(plt.Rectangle((cx, cy), cw, ch, fill=False, ec="#f08c00", lw=1.5))
    a.set_title("Full frame + crop")
    a.axis("off")

    a = ax[0, 1]
    a.imshow(raw_crop, cmap="gray", extent=extent)
    a.contour(res["beating"], levels=[0.5], colors="#4dabf7", linewidths=0.8, extent=extent,
              origin="upper")
    a.set_title("Crop + beating area (blue)")
    a.axis("off")

    a = ax[0, 2]
    a.imshow(raw_crop, cmap="gray", extent=extent)
    lo, hi = (np.nanpercentile(res["cbf_hz"], [2, 98]) if res["beating"].any() else (0, 1))
    im = a.imshow(res["cbf_hz"], cmap="turbo", vmin=lo, vmax=max(hi, lo + 0.5), extent=extent,
                  alpha=0.85)
    fig.colorbar(im, ax=a, fraction=0.046, label="Hz")
    a.set_title("CBF map (beating pixels)")
    a.axis("off")

    a = ax[0, 3]
    im = a.imshow(np.log10(np.maximum(res["snr"], 1)), cmap="magma", extent=extent)
    fig.colorbar(im, ax=a, fraction=0.046, label="log10 SNR")
    a.set_title(f"Spectral peak SNR (beating if >= {s.freq_snr_min:g})")
    a.axis("off")

    a = ax[1, 0]
    a.imshow(raw_crop, cmap="gray", extent=extent)
    im = a.imshow(res["phase"], cmap="twilight", vmin=-np.pi, vmax=np.pi, extent=extent)
    fig.colorbar(im, ax=a, fraction=0.046, label="phase (rad)")
    ttl = "Phase at field CBF"
    if sm.get("metachronal_direction_deg") is not None:
        d = math.radians(sm["metachronal_direction_deg"])
        L = 0.25 * min(w, h * 3)
        a.annotate("", xy=(w / 2 + L * math.cos(d), h / 2 + L * math.sin(d)), xytext=(w / 2, h / 2),
                   arrowprops=dict(arrowstyle="->", color="white", lw=2))
        ttl += (f"\nwave {sm['metachronal_wavelength_um']} µm, travelling "
                f"{sm['metachronal_direction_deg']:.0f}° (strength {sm['metachronal_wave_strength']:.2f})")
    a.set_title(ttl)
    a.axis("off")

    a = ax[1, 1]
    a.plot(res["freqs"], res["mean_psd"], color="#1c7ed6", lw=1)
    if sm.get("cbf_field_hz"):
        a.axvline(sm["cbf_field_hz"], color="#e03131", lw=0.8, ls="--")
    a.set_xlabel("Frequency (Hz)")
    a.set_ylabel("Normalised power")
    a.set_title("Mean spectrum of beating pixels")

    a = ax[1, 2]
    if res["beating"].any():
        fb = res["cbf_hz"][res["beating"]]
        a.hist(fb, bins=np.arange(s.beat_min_hz, s.beat_max_hz + 0.5, 0.5), color="#495057")
        a.set_xlim(max(s.beat_min_hz, np.percentile(fb, 0.5) - 3), min(s.beat_max_hz, np.percentile(fb, 99.5) + 3))
    a.set_xlabel("CBF (Hz)")
    a.set_ylabel("Pixels")
    a.set_title("CBF over beating pixels")

    a = ax[1, 3]
    if len(res["cbf_t"]):
        a.plot(1000 * res["cbf_t_s"], res["cbf_t"], "o-", color="#2f9e44", ms=3)
        a.set_xlabel("Time (ms)")
        a.set_ylabel("Field CBF (Hz)")
        a.set_title(f"CBF over time (SD {sm['cbf_over_time_sd_hz']} Hz)")
    else:
        a.text(0.5, 0.5, "clip too short", ha="center", va="center", transform=a.transAxes)
        a.set_title("CBF over time")

    for a in ax.ravel():
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
