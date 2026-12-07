"""Autocorrelation heart-rate tracker for wrist PPG (Python port of Logan's DSP4810Final.m).

This is the heart-rate *baseline*. It gives average beat spacing per window, not
beat-to-beat intervals, so it must not be used for HRV directly.

Fixes relative to the MATLAB version:
  1. Lag was taken as the raw index into the two-sided xcorr output (zero lag sits at
     index l+1), so HR = 64/index was wrong (~15 bpm). We use the one-sided ACF.
  2. Peak choice took the *last* local max, which lands on edge ripple near the maximum
     lag. We search only 0.33-1.5 s (180-40 bpm) and take the first strong peak.
  3. Window 2 s sliding by 1 sample -> 8 s window, 2 s step (fewer cut-off pulses,
     several beats per window, 4x less redundant computation).
  4. Integer-sample lags (15.6 ms at 64 Hz) -> parabolic interpolation of the peak.
  5. Band-pass 0.5-2 Hz (caps HR at 120 bpm, removes pulse harmonics) -> zero-phase
     0.5-8 Hz by default, per the agreed preprocessing.
  6. Undocumented half-wave rectification (X .* (X >= 0)) removed.
  7. avgPulse stored pulses in columns N1..N2 and summed; now averaged over real pulses.

The inverse-filter / deconvolution experiments in the MATLAB script are not ported
(dropped in favour of a matched filter, see project context).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

FS_BVP = 64.0


# --------------------------------------------------------------------------- I/O
def load_e4_csv(path: str | Path, fs_default: float = FS_BVP) -> tuple[np.ndarray, float, float | None]:
    """Load an Empatica E4 CSV (BVP.csv, EDA.csv, ...).

    Raw E4 exports have two header rows: start UNIX time, then sample rate. Logan's
    copies have these stripped, so they are detected rather than assumed.
    Returns (signal, fs, start_unix_time_or_None).
    """
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    start = None
    fs = fs_default
    if abs(data[0, 0]) > 1e8:  # looks like a UNIX timestamp -> header present
        start = float(data[0, 0])
        fs = float(data[1, 0])
        data = data[2:]
    return data[:, 0] if data.shape[1] == 1 else data, fs, start


# ------------------------------------------------------------------ preprocessing
def bandpass(x: np.ndarray, fs: float, lo: float = 0.5, hi: float = 8.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass."""
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


# ------------------------------------------------------------ autocorrelation HR
def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Biased, normalised autocorrelation r[k]/r[0] for k = 0..max_lag (via FFT).

    The biased estimator tapers with lag, which favours the fundamental over 2T.
    """
    x = x - x.mean()
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(2 * n - 1)))
    X = np.fft.rfft(x, nfft)
    r = np.fft.irfft(X * np.conj(X), nfft)[: max_lag + 1]
    return r / r[0] if r[0] > 0 else np.zeros(max_lag + 1)


def parabolic_peak(y: np.ndarray, i: int) -> tuple[float, float]:
    """Sub-sample peak location/height from a parabola through y[i-1], y[i], y[i+1]."""
    if i <= 0 or i >= len(y) - 1:
        return float(i), float(y[i])
    a, b, c = y[i - 1], y[i], y[i + 1]
    denom = a - 2 * b + c
    if denom == 0:
        return float(i), float(b)
    delta = 0.5 * (a - c) / denom
    return i + delta, b - 0.25 * (a - c) * delta


@dataclass
class HRTrack:
    t: np.ndarray         # window centre times, s
    hr_bpm: np.ndarray    # NaN where no valid peak
    ibi_s: np.ndarray     # estimated mean beat interval, s
    strength: np.ndarray  # normalised ACF value at the chosen peak (0-1), a confidence


def autocorr_hr(
    x: np.ndarray,
    fs: float = FS_BVP,
    win_s: float = 8.0,
    step_s: float = 2.0,
    min_lag_s: float = 0.33,
    max_lag_s: float = 1.5,
    rel_height: float = 0.7,
    min_strength: float = 0.2,
) -> HRTrack:
    """Windowed-ACF heart-rate track.

    In each window, candidate peaks are the local maxima of the ACF inside
    [min_lag_s, max_lag_s]. The chosen peak is the *first* candidate whose height is at
    least rel_height x the tallest candidate. This avoids locking onto 2T (half-rate)
    while ignoring small ripples. Windows whose best peak is below min_strength give NaN.
    """
    win = int(round(win_s * fs))
    step = int(round(step_s * fs))
    lo = int(np.floor(min_lag_s * fs))
    hi = int(np.ceil(max_lag_s * fs))
    starts = np.arange(0, len(x) - win + 1, step)

    t = (starts + win / 2) / fs
    ibi = np.full(len(starts), np.nan)
    strength = np.full(len(starts), np.nan)

    for k, s in enumerate(starts):
        r = acf(x[s : s + win], hi + 1)
        seg = r[lo : hi + 1]
        pk, _ = find_peaks(seg)
        if pk.size == 0:
            continue
        tallest = seg[pk].max()
        if tallest < min_strength:
            continue
        i = pk[np.argmax(seg[pk] >= rel_height * tallest)] + lo
        lag, h = parabolic_peak(r, i)
        ibi[k] = lag / fs
        strength[k] = h

    return HRTrack(t=t, hr_bpm=60.0 / ibi, ibi_s=ibi, strength=strength)


# ---------------------------------------------------------- troughs and template
def local_minima(x: np.ndarray) -> np.ndarray:
    """Indices of strict local minima (port of indLMin)."""
    return np.flatnonzero((x[1:-1] < x[:-2]) & (x[1:-1] < x[2:])) + 1


def avg_pulse(x: np.ndarray, first: int, last: int, length: int = 100) -> np.ndarray:
    """Average pulse between consecutive troughs `first`..`last` (inclusive, 0-based).

    Each pulse is min-max normalised and truncated/zero-padded to `length` samples
    (port of avgPulse/makePulse). Returns the mean pulse, unit-sum like the MATLAB
    code, ready to use as a matched-filter template.
    """
    tr = local_minima(x)
    pulses = []
    for k in range(first, last + 1):
        y = x[tr[k] : tr[k + 1] + 1]
        y = (y - y.min()) / np.ptp(y)
        y = y[1 : length + 1]  # makePulse drops the first sample
        pulses.append(np.pad(y, (0, length - len(y))))
    p = np.mean(pulses, axis=0)
    return p / p.sum()


# ------------------------------------------------------------------------- demo
def _demo(bvp_path: Path, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw, fs, _ = load_e4_csv(bvp_path)
    seg = slice(19999, 30000)  # same excerpt as DSP4810Final.m (Xraw(2e4:3e4))
    x = bandpass(raw, fs)[seg]  # filter the full record, then cut: no edge transients
    t0 = seg.start / fs

    track = autocorr_hr(x, fs)
    track.t += t0

    tr = local_minima(bandpass(raw, fs, 0.5, 2.0)[seg])  # smooth troughs for reference
    t_tr = tr[1:] / fs + t0
    hr_tr = 60.0 * fs / np.diff(tr)

    print(f"ACF HR: median {np.nanmedian(track.hr_bpm):.1f} bpm, "
          f"{np.mean(np.isnan(track.hr_bpm)):.0%} windows rejected")
    print(f"Trough-to-trough HR: median {np.median(hr_tr):.1f} bpm over {len(hr_tr)} beats")

    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    tt = np.arange(len(x)) / fs + t0
    ax[0].plot(tt, x, lw=0.6)
    ax[0].set_ylabel("BVP, 0.5-8 Hz")
    ax[1].plot(t_tr, hr_tr, ".", ms=3, alpha=0.5, label="trough-to-trough (per beat)")
    ax[1].plot(track.t, track.hr_bpm, "-o", ms=3, label="ACF, 8 s window / 2 s step")
    ax[1].set_ylabel("HR, bpm")
    ax[1].set_xlabel("time, s")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    import sys

    here = Path(__file__).resolve().parent
    bvp = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "csv" / "BVP.csv"
    _demo(bvp, here / "autocorr_hr_demo.png")
