"""Autocorrelation heart-rate tracker (fixed Python port of Logan's DSP4810Final.m).
Gives average HR per 8 s window, not beat-to-beat intervals."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

FS_BVP = 64.0


# --------------------------------------------------------------------------- I/O
def load_e4_csv(path: str | Path, fs_default: float = FS_BVP) -> tuple[np.ndarray, float, float | None]:
    """Load an Empatica E4 CSV; returns (signal, fs, start_time or None)."""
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
    """Normalised autocorrelation r[k]/r[0] for lags 0..max_lag."""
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
    """HR per window from the first strong autocorrelation peak between 0.33 and 1.5 s."""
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
    """Average trough-to-trough pulse (port of Logan's avgPulse), unit sum."""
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
