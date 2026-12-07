import sys

import numpy as np

from autocorr_hr import bandpass
from beats import detect_beats, detect_troughs_safe, reject_intervals
from load import ACTIVITIES, load_subject

FS = 64.0
LAGS = np.arange(-0.5, 3.0, 0.004)


def count_matches(r, b, lag, tol=0.1):
    used = set()
    n = 0
    for t in r + lag:
        if len(b) == 0:
            break
        k = int(np.argmin(np.abs(b - t)))
        if abs(b[k] - t) <= tol and k not in used:
            used.add(k)
            n += 1
    return n


def best_lag(r, b):
    scores = [np.mean(np.min(np.abs(b[None, :] - (r[:, None] + L)), axis=1) < 0.05) for L in LAGS]
    return LAGS[int(np.argmax(scores))]


def rmssd(t, valid=None):
    ibi = np.diff(t)
    if valid is None:
        valid = (ibi >= 0.33) & (ibi <= 1.5)
    ok = valid[1:] & valid[:-1]
    if ok.sum() < 5:
        return np.nan
    return np.sqrt(np.mean(np.diff(ibi)[ok] ** 2)) * 1000


def score(r_all, b_all, t0, t1):
    matched = n_r = n_b = 0
    for a in np.arange(t0, t1 - 30, 60):
        r = r_all[(r_all >= a) & (r_all < a + 60)]
        nearby = b_all[(b_all >= a - 1) & (b_all < a + 63)]
        if len(r) == 0 or len(nearby) == 0:
            continue
        lag = best_lag(r, nearby)
        b = b_all[(b_all >= a + lag) & (b_all < a + 60 + lag)]
        matched += count_matches(r, b, lag)
        n_r += len(r)
        n_b += len(b)
    return matched / max(n_r, 1), matched / max(n_b, 1)


def run(sid):
    s = load_subject(sid)
    x = bandpass(s.bvp, FS)
    r = s.rpeak_times
    detectors = {
        "upslope": detect_beats(x, FS, "slope", prefiltered=True),
        "troughs": detect_troughs_safe(x, FS, prefiltered=True),
    }

    for name, b in detectors.items():
        print(f"\n{sid} - {name} ({len(b)} beats, {len(r)} R-peaks)")
        print(f"{'activity':>13} {'sens':>5} {'prec':>5} {'RMSSD ECG':>10} {'RMSSD PPG':>10}")
        for act, t0, t1 in s.segments():
            if act == 0:
                continue
            sens, prec = score(r, b, t0, t1)
            bs = b[(b >= t0) & (b < t1)]
            _, valid = reject_intervals(bs)
            print(f"{ACTIVITIES[act]:>13} {sens:5.0%} {prec:5.0%} "
                  f"{rmssd(r[(r >= t0) & (r < t1)]):10.1f} {rmssd(bs, valid):10.1f}")


if __name__ == "__main__":
    for sid in sys.argv[1:] or ["S1"]:
        run(sid)
