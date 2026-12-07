"""PPG beat detectors. Every detector returns beat times in seconds."""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from autocorr_hr import bandpass, parabolic_peak

FS = 64.0
MIN_IBI_S, MAX_IBI_S = 0.33, 1.5


# ---------------------------------------------------------------------- helpers
def _moving_rms(s: np.ndarray, win: int) -> np.ndarray:
    return np.sqrt(uniform_filter1d(s * s, max(win, 1), mode="nearest")) + 1e-12


def _refine(s: np.ndarray, idx: np.ndarray, fs: float) -> np.ndarray:
    """Parabolic sub-sample refinement, returned in seconds."""
    return np.array([parabolic_peak(s, int(i))[0] for i in idx]) / fs


def _track(score: np.ndarray, cand: np.ndarray, fs: float, t_init: float | None = None,
           win_lo: float = 0.6, win_hi: float = 1.4, n_med: int = 8,
           early_frac: float = 0.8) -> np.ndarray:
    """Pick beats from candidates: next beat in [0.6T, 1.4T], T = median of the last 8 intervals."""
    if cand.size < 2:
        return cand
    tc = cand / fs
    sc = score[cand]

    # Initial T: median spacing of strong candidates in the first 15 s.
    if t_init is None:
        first = cand[(tc < tc[0] + 15) & (sc >= np.median(sc))]
        d = np.diff(first) / fs
        d = d[(d >= MIN_IBI_S) & (d <= MAX_IBI_S)]
        t_init = float(np.median(d)) if d.size else 0.8
    ibis = deque([t_init], maxlen=n_med)
    amps = deque([float(np.median(sc))], maxlen=n_med)

    # Start at the strongest candidate within the first 1.5 s.
    j = int(np.argmax(np.where(tc < tc[0] + 1.5, sc, -np.inf)))
    chosen = [j]
    while True:
        T = float(np.median(ibis))
        t0 = tc[j]
        nxt = np.arange(j + 1, len(tc))
        if nxt.size == 0:
            break
        dt = tc[nxt] - t0
        typical = float(np.median(amps))

        # (3a) HR rose: strong candidate between the refractory limit and 0.6T.
        early = nxt[(dt >= MIN_IBI_S) & (dt < win_lo * T) & (sc[nxt] >= early_frac * typical)]
        in_win = nxt[(dt >= win_lo * T) & (dt <= win_hi * T)]
        if early.size:
            k = early[0]
        elif in_win.size:
            # (2) best candidate, weighted towards the expected position t0 + T
            w = np.exp(-0.5 * ((tc[in_win] - t0 - T) / (0.25 * T)) ** 2)
            k = in_win[np.argmax(sc[in_win] * (0.5 + 0.5 * w))]
        else:
            # (3b) nothing in the window: restart at the next candidate after it
            later = nxt[dt > win_hi * T]
            if later.size == 0:
                break
            k = later[0]
            chosen.append(k)
            j = k
            continue

        ibi = tc[k] - t0
        if MIN_IBI_S <= ibi <= MAX_IBI_S:
            ibis.append(ibi)
            amps.append(float(sc[k]))
        chosen.append(k)
        j = k
    return cand[np.array(chosen)]


# --------------------------------------------------------------- fiducial detector
def fiducial_signal(x: np.ndarray, fs: float, fiducial: str) -> np.ndarray:
    if fiducial == "slope":
        return np.gradient(x) * fs
    if fiducial == "trough":
        return -x
    if fiducial == "peak":
        return x
    raise ValueError(f"unknown fiducial {fiducial!r}")


def detect_beats(x: np.ndarray, fs: float = FS, fiducial: str = "slope",
                 k_height: float = 0.8, env_s: float = 3.0, prefiltered: bool = False,
                 t_init: float | None = None) -> np.ndarray:
    """Beat times (s) from one fiducial point per pulse: 'slope', 'trough' or 'peak'."""
    if not prefiltered:
        x = bandpass(x, fs)
    s = fiducial_signal(x, fs, fiducial)
    s = s / _moving_rms(s, int(env_s * fs))  # amplitude-normalised score
    cand, _ = find_peaks(s, height=k_height, distance=int(MIN_IBI_S * fs))
    idx = _track(s, cand, fs, t_init=t_init)
    return _refine(s, idx, fs)


# ------------------------------------------------- Logan: moving average + troughs
def moving_average(x: np.ndarray, n: int) -> np.ndarray:
    """Centred n-point moving average (no delay)."""
    return uniform_filter1d(x, max(int(n), 1), mode="nearest")


def detect_troughs_ma(x: np.ndarray, fs: float = FS, ma_s: float = 0.25,
                      prefiltered: bool = False, safeguards: bool = False) -> np.ndarray:
    """Logan's method: moving average, then every trough is a beat."""
    if not prefiltered:
        x = bandpass(x, fs)
    y = moving_average(x, round(ma_s * fs))
    if safeguards:
        return detect_beats(y, fs, "trough", prefiltered=True)
    i = np.flatnonzero((y[1:-1] < y[:-2]) & (y[1:-1] < y[2:])) + 1
    return _refine(-y, i, fs)


def detect_troughs_safe(x: np.ndarray, fs: float = FS, ma_s: float = 0.25,
                        k_prom: float = 0.5, env_s: float = 4.0,
                        prefiltered: bool = False) -> np.ndarray:
    """Logan's troughs with a 0.33 s minimum gap and a minimum depth (0.5 x local RMS).
    Run reject_intervals() on the result before computing HRV."""
    if not prefiltered:
        x = bandpass(x, fs)
    y = moving_average(x, round(ma_s * fs))
    env = _moving_rms(y - uniform_filter1d(y, int(env_s * fs), mode="nearest"), int(env_s * fs))
    idx, props = find_peaks(-y, distance=int(MIN_IBI_S * fs), prominence=0)
    keep = props["prominences"] >= k_prom * env[idx]
    return _refine(-y, idx[keep], fs)


# ----------------------------------------------------------------- matched filter
def pulse_template(x: np.ndarray, beat_t: np.ndarray, fs: float = FS,
                   pre_s: float = 0.25, post_s: float = 0.45) -> np.ndarray:
    """Median pulse around the given beats, zero-mean and unit norm."""
    pre, post = int(round(pre_s * fs)), int(round(post_s * fs))
    idx = np.round(beat_t * fs).astype(int)
    idx = idx[(idx - pre >= 0) & (idx + post < len(x))]
    segs = np.stack([x[i - pre : i + post + 1] for i in idx])
    segs = (segs - segs.mean(1, keepdims=True)) / (segs.std(1, keepdims=True) + 1e-12)
    tpl = np.median(segs, axis=0)
    tpl -= tpl.mean()
    return tpl / np.linalg.norm(tpl)


def ncc(x: np.ndarray, tpl: np.ndarray, pre: int) -> np.ndarray:
    """Normalised cross-correlation in [-1, 1]; ncc[n] compares tpl with x[n-pre : n-pre+L]."""
    L = len(tpl)
    num = np.correlate(x, tpl, mode="valid")  # sum_m x[n+m] tpl[m], n = window start
    mu = uniform_filter1d(x, L, mode="nearest")
    ex2 = uniform_filter1d(x * x, L, mode="nearest")
    c = L // 2  # uniform_filter1d is centred: window start n -> centre n + L//2
    mu_w, ex2_w = mu[c : c + len(num)], ex2[c : c + len(num)]
    sd = np.sqrt(np.maximum(ex2_w - mu_w**2, 0) * L) + 1e-12
    r = num / sd  # tpl is zero-mean, so subtracting the window mean is not needed
    out = np.full(len(x), -1.0)
    out[pre : pre + len(r)] = r
    return out


def detect_beats_matched(x: np.ndarray, fs: float = FS, min_ncc: float = 0.5,
                         prefiltered: bool = False, seed_beats: np.ndarray | None = None,
                         pre_s: float = 0.25, post_s: float = 0.45,
                         block_s: float | None = 60.0) -> np.ndarray:
    """Beat times (s) from normalised cross-correlation with an average pulse template."""
    if not prefiltered:
        x = bandpass(x, fs)
    if seed_beats is None:
        seed_beats = detect_beats(x, fs, prefiltered=True)
    pre = int(round(pre_s * fs))
    g_tpl = pulse_template(x, seed_beats, fs, pre_s, post_s)

    if block_s is None:
        r = ncc(x, g_tpl, pre)
    else:
        r = np.full(len(x), -1.0)
        B = int(block_s * fs)
        pad = len(g_tpl)
        for b0 in range(0, len(x), B):
            b1 = min(b0 + B, len(x))
            sb = seed_beats[(seed_beats * fs >= b0) & (seed_beats * fs < b1)]
            tpl = pulse_template(x, sb, fs, pre_s, post_s) if sb.size >= 10 else g_tpl
            lo, hi = max(b0 - pad, 0), min(b1 + pad, len(x))
            r[b0:b1] = ncc(x[lo:hi], tpl, pre)[b0 - lo : b1 - lo]

    cand, _ = find_peaks(r, height=min_ncc, distance=int(MIN_IBI_S * fs))
    idx = _track(r, cand, fs)
    return _refine(r, idx, fs)


# ------------------------------------------------------------- interval rejection
def reject_intervals(beat_t: np.ndarray, rel_tol: float = 0.2, n_med: int = 11
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Beat intervals plus a mask that drops ones outside 0.33-1.5 s or >20% off the local median."""
    ibi = np.diff(beat_t)
    valid = (ibi >= MIN_IBI_S) & (ibi <= MAX_IBI_S)
    h = n_med // 2
    med = np.array([np.median(ibi[max(0, i - h) : i + h + 1][valid[max(0, i - h) : i + h + 1]])
                    if valid[max(0, i - h) : i + h + 1].any() else np.nan
                    for i in range(len(ibi))])
    valid &= np.abs(ibi - med) <= rel_tol * med
    return ibi, valid
