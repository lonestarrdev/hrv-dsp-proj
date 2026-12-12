"""ppg beat detectors, all return beat times in seconds"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from autocorr_hr import bandpass, parabolic_peak

FS = 64.0
MIN_IBI = 0.33  # s, ~180 bpm
MAX_IBI = 1.5   # s, 40 bpm


def moving_rms(s, win):
    return np.sqrt(uniform_filter1d(s * s, max(win, 1), mode="nearest")) + 1e-12


def moving_average(x, n):
    return uniform_filter1d(x, max(int(n), 1), mode="nearest")


def refine(s, idx, fs):
    # sub-sample peak position, in seconds
    return np.array([parabolic_peak(s, int(i))[0] for i in idx]) / fs


def track(score, cand, fs):
    """walk through the candidate peaks picking one per beat
    next beat should be in [0.6T, 1.4T], T = median of the last 8 intervals"""
    if len(cand) < 2:
        return cand
    tc = cand / fs
    sc = score[cand]

    # starting T: median gap between the strong candidates in the first 15 s
    first = cand[(tc < tc[0] + 15) & (sc >= np.median(sc))]
    d = np.diff(first) / fs
    d = d[(d >= MIN_IBI) & (d <= MAX_IBI)]
    ibis = [np.median(d) if len(d) else 0.8]
    amps = [np.median(sc)]

    # start on the strongest candidate in the first 1.5 s
    j = int(np.argmax(np.where(tc < tc[0] + 1.5, sc, -np.inf)))
    chosen = [j]
    while j + 1 < len(tc):
        T = np.median(ibis[-8:])
        typical = np.median(amps[-8:])
        nxt = np.arange(j + 1, len(tc))
        dt = tc[nxt] - tc[j]

        early = nxt[(dt >= MIN_IBI) & (dt < 0.6 * T) & (sc[nxt] >= 0.8 * typical)]
        in_win = nxt[(dt >= 0.6 * T) & (dt <= 1.4 * T)]
        if len(early):
            # hr went up, take the strong early one
            k = early[0]
        elif len(in_win):
            # best candidate, nudged towards where we expect the beat
            w = np.exp(-0.5 * ((tc[in_win] - tc[j] - T) / (0.25 * T)) ** 2)
            k = in_win[np.argmax(sc[in_win] * (0.5 + 0.5 * w))]
        else:
            # nothing in the window, restart at the next candidate
            later = nxt[dt > 1.4 * T]
            if len(later) == 0:
                break
            chosen.append(later[0])
            j = later[0]
            continue

        ibi = tc[k] - tc[j]
        if MIN_IBI <= ibi <= MAX_IBI:
            ibis.append(ibi)
            amps.append(sc[k])
        chosen.append(k)
        j = k
    return cand[np.array(chosen)]


def detect_beats(x, fs=FS, fiducial="slope", k_height=0.8, env_s=3.0, prefiltered=False):
    """one beat per pulse at the max upslope ('slope') or the foot ('trough')"""
    if not prefiltered:
        x = bandpass(x, fs)
    s = np.gradient(x) * fs if fiducial == "slope" else -x
    s = s / moving_rms(s, int(env_s * fs))  # normalise so the threshold works at any amplitude
    cand, _ = find_peaks(s, height=k_height, distance=int(MIN_IBI * fs))
    return refine(s, track(s, cand, fs), fs)


def detect_troughs_safe(x, fs=FS, ma_s=0.25, k_prom=0.5, env_s=4.0, prefiltered=False):
    """logan's moving average + troughs, plus a 0.33 s min gap and min depth (0.5 x local rms)"""
    if not prefiltered:
        x = bandpass(x, fs)
    y = moving_average(x, round(ma_s * fs))
    env = moving_rms(y - moving_average(y, int(env_s * fs)), int(env_s * fs))
    idx, props = find_peaks(-y, distance=int(MIN_IBI * fs), prominence=0)
    keep = props["prominences"] >= k_prom * env[idx]
    return refine(-y, idx[keep], fs)


def reject_intervals(beat_t, rel_tol=0.2, n_med=11):
    """intervals + a mask dropping ones outside 0.33-1.5 s or >20% off the local median"""
    ibi = np.diff(beat_t)
    valid = (ibi >= MIN_IBI) & (ibi <= MAX_IBI)
    h = n_med // 2
    med = np.full(len(ibi), np.nan)
    for i in range(len(ibi)):
        w = ibi[max(0, i - h): i + h + 1][valid[max(0, i - h): i + h + 1]]
        if len(w):
            med[i] = np.median(w)
    valid &= np.abs(ibi - med) <= rel_tol * med
    return ibi, valid
