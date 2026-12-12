"""nlms motion-artifact removal: wrist accelerometer is the noise reference, the error is the cleaned ppg
lms_clean(ppg, acc, fs) returns a cleaned ppg, same length and rate (same interface as ssa)"""
import numpy as np

from autocorr_hr import bandpass

try:
    from numba import njit
except ImportError:
    def njit(f):
        return f


@njit
def _nlms(d, u, n_taps, mu, eps):
    n, c = u.shape
    half = n_taps // 2
    w = np.zeros(n_taps * c)
    x = np.zeros(n_taps * c)
    e = np.zeros(n)
    for i in range(n):
        for ch in range(c):
            for k in range(n_taps):
                j = i + half - k
                x[ch * n_taps + k] = u[j, ch] if 0 <= j < n else 0.0
        y = 0.0
        p = eps
        for m in range(n_taps * c):
            y += w[m] * x[m]
            p += x[m] * x[m]
        e[i] = d[i] - y
        g = mu * e[i] / p
        for m in range(n_taps * c):
            w[m] += g * x[m]
    return e


def nlms(d, u, n_taps=16, mu=0.01, eps=None):
    """multichannel nlms, taps centred on the current sample so the filter can lead or lag
    eps floors the input power (default: its average) so a quiet reference can't blow up the step"""
    u = np.asarray(u, dtype=float)
    if u.ndim == 1:
        u = u[:, None]
    if eps is None:
        eps = n_taps * float(np.sum(np.mean(u ** 2, axis=0)))
    return _nlms(np.asarray(d, dtype=float), np.ascontiguousarray(u), int(n_taps), float(mu), float(eps))


def lms_clean(ppg, acc, fs=64.0, n_taps=16, mu=0.01):
    """band-pass ppg and acc (0.5-8 hz), z-score both, then remove what the acc predicts
    acc: (n, 3) at the same rate as ppg (load.Subject.acc_wrist_64())"""
    n = min(len(ppg), len(acc))
    d = bandpass(np.asarray(ppg, dtype=float)[:n], fs)
    u = np.column_stack([bandpass(a, fs) for a in np.asarray(acc, dtype=float)[:n].T])
    scale = np.std(d)
    d = d / scale
    u = u / (np.std(u, axis=0) + 1e-12)
    return nlms(d, u, n_taps, mu) * scale
