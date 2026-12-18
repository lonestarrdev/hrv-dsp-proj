"""
How it works (per sliding window, then overlap-added back together):
  1. Band-pass PPG and ACC (default 0.5-8 Hz, same as the adaptive-filter section).
  2. Embed the PPG window into an L x K Hankel "trajectory" matrix and take its SVD.
     Each singular triple (u_i, s_i, v_i) is an oscillatory building block of the signal.
  3. Find the dominant frequency of every component (FFT of its eigenvector u_i).
  4. Find the dominant motion frequencies from the accelerometer spectrum.
  5. Drop components whose frequency matches a motion frequency (or its 2nd harmonic),
     drop components outside the cardiac band, and drop tiny noise components.
  6. Rebuild the window from the kept components (diagonal averaging), then
     overlap-add all windows with a Hann taper.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def _bandpass(x, fs, lo, hi, order=4, axis=-1):
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=axis)


def _as_acc_matrix(acc):
    """Return accelerometer as (n_axes, N)."""
    acc = np.asarray(acc, dtype=float)
    if acc.ndim == 1:
        return acc[None, :]
    if acc.ndim != 2:
        raise ValueError("acc must be 1-D or 2-D")
    # assume the long dimension is time
    return acc if acc.shape[1] >= acc.shape[0] else acc.T


def _hankel(x, L):
    K = len(x) - L + 1
    idx = np.arange(L)[:, None] + np.arange(K)[None, :]
    return x[idx]


def _diag_average(X):
    """Hankelize an L x K matrix back into a 1-D series of length L+K-1."""
    L, K = X.shape
    N = L + K - 1
    idx = (np.arange(L)[:, None] + np.arange(K)[None, :]).ravel()
    out = np.bincount(idx, weights=X.ravel(), minlength=N)
    cnt = np.bincount(idx, minlength=N)
    return out / cnt


def _dominant_freq(v, fs, nfft):
    spec = np.abs(np.fft.rfft(v - v.mean(), n=nfft))
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    return freqs[np.argmax(spec)]


def _acc_peaks(acc_win, fs, band, nfft, n_peaks, rel_height):
    """Dominant motion frequencies across all accelerometer axes in one window."""
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    inband = (freqs >= band[0]) & (freqs <= band[1])
    taper = np.hanning(acc_win.shape[1])
    peaks = []
    for ax in acc_win:
        spec = np.abs(np.fft.rfft((ax - ax.mean()) * taper, n=nfft))
        spec[~inband] = 0
        if spec.max() <= 0:
            continue
        pk, props = signal.find_peaks(spec, height=rel_height * spec.max())
        top = pk[np.argsort(props["peak_heights"])[::-1][:n_peaks]]
        peaks.extend(freqs[top])
    return np.array(sorted(set(np.round(peaks, 3))))


#main
def ssa_clean_ppg(
    ppg,
    acc,
    fs: float = 64.0,
    acc_fs: float | None = None,
    win_s: float = 8.0,
    step_s: float = 2.0,
    L_s: float = 3.0,
    band=(0.5, 8.0),
    hr_band=(0.5, 3.5),
    var_keep: float = 0.99,
    freq_tol: float = 0.15,
    n_harmonics: int = 4,
    max_hr_jump: float = 0.25,
    acc_min_std: float | None = None,
    hr_guard: bool = True,
    return_info: bool = False,
):
    """
    Remove motion artifacts from PPG using accelerometer-guided SSA.

    Parameters:
    win_s, step_s : analysis window length / hop in seconds 
    L_s : SSA embedding (lag) window in seconds. Must be > one heartbeat period
          at the lowest HR we care about; ~3 s works well at 64 Hz.
    band : band in Hz kept in the output
    hr_band : where the heart-rate fundamental is searched (0.5-3.5 Hz = 30-210 bpm).
    var_keep : keep the leading components that explain this fraction of variance
    freq_tol : components within +/- this many Hz of a motion peak are removed.
    n_harmonics : remove components near 1x..n x each motion frequency. Squared/
                  nonlinear artifacts put energy at motion harmonics, so 4 is the default.
    max_hr_jump : the HR estimate may move at most this many Hz between windows
                  (0.25 Hz per 2 s step = 15 bpm), which keeps it locked on the pulse.
    acc_min_std : if the band-passed accelerometer std in a window is below this,
                  the window is treated as "no motion" and only SSA denoising is
                  applied. None = automatic (2x the 10th-percentile window std).
    hr_guard : don't remove a component that sits at the previous window's heart rate
               or its 2nd/3rd harmonic (protects the pulse when motion shares its frequency).
    return_info : also return a dict with per-window diagnostics.

    Returns:
    clean : np.ndarray, same length as ppg, sampled at fs.
    info  : dict (only if return_info=True).
    """

    ppg = np.asarray(ppg, dtype=float).ravel()
    N = len(ppg)
    acc = _as_acc_matrix(acc)
    acc_fs = fs if acc_fs is None else acc_fs

    #bring accelerometer onto the PPG time base
    if acc_fs != fs:
        from fractions import Fraction
        fr = Fraction(fs / acc_fs).limit_denominator(1000)
        acc = signal.resample_poly(acc, fr.numerator, fr.denominator, axis=1)
    if acc.shape[1] < N:
        acc = np.pad(acc, ((0, 0), (0, N - acc.shape[1])), mode="edge")
    acc = acc[:, :N]

    #band-limit both
    ppg_bp = _bandpass(ppg, fs, *band)
    acc_bp = _bandpass(acc, fs, *band, axis=1)

    win = int(round(win_s * fs))
    step = int(round(step_s * fs))
    L = int(round(L_s * fs))
    if N < win:                      # short input: one window covering everything
        win = N
        L = min(L, N // 2)
    nfft = 4096

    starts = list(range(0, max(N - win, 0) + 1, step))
    if starts[-1] + win < N:
        starts.append(N - win)

    acc_std = np.array([acc_bp[:, s:s + win].std(axis=1).max() for s in starts])
    if acc_min_std is None:
        acc_min_std = 2.0 * np.percentile(acc_std, 10)

    out = np.zeros(N)
    wsum = np.zeros(N)
    taper = np.hanning(win + 2)[1:-1]          # strictly positive Hann taper
    prev_hr = None
    info = {"window_start": [], "motion": [], "acc_peaks": [], "removed_freqs": [],
            "kept_freqs": [], "hr_hz": []}

    for wi, s in enumerate(starts):
        x = ppg_bp[s:s + win]
        mu = x.mean()
        X = _hankel(x - mu, L)
        U, S, Vt = np.linalg.svd(X, full_matrices=False)

        # leading components by variance
        frac = np.cumsum(S**2) / np.sum(S**2)
        n_lead = int(np.searchsorted(frac, var_keep) + 1)
        # frequency of each component, measured on its reconstruction over the whole window
        comp_f = np.array([_dominant_freq(_diag_average(S[i] * np.outer(U[:, i], Vt[i])), fs, nfft)
                           for i in range(n_lead)])

        motion = acc_std[wi] > acc_min_std
        mpk = _acc_peaks(acc_bp[:, s:s + win], fs, band, nfft, 3, 0.3) if motion else np.array([])
        targets = (np.outer(np.arange(1, n_harmonics + 1), mpk).ravel()
                   if len(mpk) else np.array([]))

        keep = (comp_f >= band[0]) & (comp_f <= band[1])
        removed = []
        for i in range(n_lead):
            if not keep[i] or len(targets) == 0:
                continue
            if np.min(np.abs(targets - comp_f[i])) <= freq_tol:
                if hr_guard and prev_hr is not None and np.min(np.abs(comp_f[i] - prev_hr * np.array([1, 2, 3]))) <= freq_tol / 2:
                    continue  # looks like the heartbeat itself -- keep it
                keep[i] = False
                removed.append(comp_f[i])

        if not keep.any():          # never return an empty window: keep strongest in-band comp
            inb = np.where((comp_f >= band[0]) & (comp_f <= band[1]))[0]
            keep[inb[0] if len(inb) else 0] = True

        idx = np.where(keep)[0]
        Xr = (U[:, idx] * S[idx]) @ Vt[idx, :]
        y = _diag_average(Xr)

        # heart-rate estimate of this cleaned window (for hr_guard + diagnostics)
        spec = np.abs(np.fft.rfft(y * np.hanning(win), n=nfft))
        fr = np.fft.rfftfreq(nfft, 1 / fs)
        lo, hi = hr_band
        if prev_hr is not None:
            lo, hi = max(lo, prev_hr - max_hr_jump), min(hi, prev_hr + max_hr_jump)
        spec[(fr < lo) | (fr > hi)] = 0
        prev_hr = fr[np.argmax(spec)]

        out[s:s + win] += taper * y
        wsum[s:s + win] += taper

        if return_info:
            info["window_start"].append(s / fs)
            info["motion"].append(bool(motion))
            info["acc_peaks"].append(mpk.tolist())
            info["removed_freqs"].append(removed)
            info["kept_freqs"].append(comp_f[idx].tolist())
            info["hr_hz"].append(prev_hr)

    clean = out / np.maximum(wsum, 1e-12)
    clean = _bandpass(clean, fs, *band)       # remove any seams from overlap-add
    return (clean, info) if return_info else clean


def ssa_clean(ppg, acc, fs=64.0, **kw):
    """same signature as lms.lms_clean: acc is (n, 3) already at the ppg rate (s.acc_wrist_64())"""
    return ssa_clean_ppg(ppg, acc, fs=fs, acc_fs=fs, **kw)


__all__ = ["ssa_clean", "ssa_clean_ppg"]