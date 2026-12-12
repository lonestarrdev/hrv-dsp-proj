"""autocorrelation heart rate (python port of logan's DSP4810Final.m with the fixes)
gives the average hr per 8 s window, not beat to beat"""
import sys

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


def load_e4_csv(path):
    # e4 csv: first row is the start time, second the sample rate, then data
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    fs = 64.0
    if abs(data[0, 0]) > 1e8:
        fs = data[1, 0]
        data = data[2:]
    return data[:, 0], fs


def bandpass(x, fs, lo=0.5, hi=8.0, order=4):
    """zero-phase butterworth band-pass"""
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def acf(x, max_lag):
    # normalised autocorrelation via fft, lags 0..max_lag
    x = x - x.mean()
    nfft = 1 << int(np.ceil(np.log2(2 * len(x) - 1)))
    X = np.fft.rfft(x, nfft)
    r = np.fft.irfft(X * np.conj(X), nfft)[: max_lag + 1]
    return r / r[0] if r[0] > 0 else np.zeros(max_lag + 1)


def parabolic_peak(y, i):
    """fit a parabola through y[i-1..i+1], returns (sub-sample position, height)"""
    if i <= 0 or i >= len(y) - 1:
        return float(i), float(y[i])
    a, b, c = y[i - 1], y[i], y[i + 1]
    if a - 2 * b + c == 0:
        return float(i), float(b)
    d = 0.5 * (a - c) / (a - 2 * b + c)
    return i + d, b - 0.25 * (a - c) * d


def autocorr_hr(x, fs=64.0, win_s=8.0, step_s=2.0, min_lag_s=0.33, max_lag_s=1.5, min_strength=0.2):
    """hr per window from the first acf peak between 0.33 and 1.5 s, returns (t, hr)
    first peak not the tallest, arm swing can make a taller one at a longer lag"""
    win, step = int(round(win_s * fs)), int(round(step_s * fs))
    lo, hi = int(np.floor(min_lag_s * fs)), int(np.ceil(max_lag_s * fs))
    starts = np.arange(0, len(x) - win + 1, step)
    ibi = np.full(len(starts), np.nan)
    for k, s in enumerate(starts):
        r = acf(x[s: s + win], hi + 1)
        pk, _ = find_peaks(r[lo: hi + 1])
        if len(pk) == 0 or r[lo + pk].max() < min_strength:
            continue
        ibi[k] = parabolic_peak(r, lo + pk[0])[0] / fs
    t = (starts + win / 2) / fs
    return t, 60.0 / ibi


if __name__ == "__main__":
    # quick check on logan's s1 csv, same excerpt as his script
    path = sys.argv[1] if len(sys.argv) > 1 else "csv/BVP.csv"
    raw, fs = load_e4_csv(path)
    x = bandpass(raw, fs)[19999:30000]
    t, hr = autocorr_hr(x, fs)
    print(f"acf hr: median {np.nanmedian(hr):.1f} bpm, {np.mean(np.isnan(hr)):.0%} windows rejected")
