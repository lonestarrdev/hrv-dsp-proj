"""Logan's proposal: moving-average filter, then troughs. Sweep the MA length on S1.

Beat accuracy is scored only on clean stretches where the wrist/chest clock offset can be
re-estimated each minute (see the CAVEAT in beats_eval.py). RMSSD per activity needs no
beat matching and covers the whole recording.

Usage: python trough_ma_experiment.py [S1]
"""
from __future__ import annotations

import sys

import numpy as np

from autocorr_hr import bandpass
from beats import detect_beats, detect_troughs_ma, reject_intervals
from beats_eval import logan_troughs, match, rmssd
from load import ACTIVITIES, load_subject

CLEAN = [(100, 700), (8260, 8980)]  # S1 sitting / working, offset recoverable per minute
LAGS = np.arange(-0.5, 3.0, 0.004)


def aligned_score(r, b, blocks=CLEAN, tol=0.1):
    tp = nr = nb = 0
    for t0, t1 in blocks:
        for a in range(t0, t1, 60):
            rs = r[(r >= a) & (r < a + 60)]
            bb = b[(b >= a - 1) & (b < a + 63)]
            sc = [np.mean(np.min(np.abs(bb[None, :] - (rs[:, None] + L)), 1) < 0.05) for L in LAGS]
            L = LAGS[int(np.argmax(sc))]
            bs = b[(b >= a + L) & (b < a + 60 + L)]
            m = match(rs, bs, L, tol)
            tp += (m >= 0).sum(); nr += len(rs); nb += len(bs)
    return tp / nr, tp / nb


def main(sid="S1"):
    s = load_subject(sid)
    fs = 64.0
    x = bandpass(s.bvp, fs)
    r = s.rpeak_times
    dets = {"Logan original (0.5-2 Hz, no MA)": logan_troughs(s.bvp, fs)}
    for ma in (0.125, 0.25, 0.375, 0.5):
        dets[f"MA {ma*1000:.0f} ms + troughs"] = detect_troughs_ma(x, fs, ma, prefiltered=True)
    dets["MA 250 ms + troughs + safeguards"] = detect_troughs_ma(x, fs, 0.25, True, True)
    dets["upslope + safeguards (beats.py)"] = detect_beats(x, fs, "slope", prefiltered=True)

    segs = [(a, t0, t1) for a, t0, t1 in s.segments() if a != 0]
    acts = [ACTIVITIES[a][:7] for a, _, _ in segs]
    print(f"{sid}: {len(r)} R-peaks.  sens/prec on clean aligned stretches; RMSSD ms by activity\n")
    print(f"{'detector':34s} {'beats':>6s} {'sens':>5s} {'prec':>5s}  " + " ".join(f"{a:>7s}" for a in acts))
    ecg = [rmssd(r[(r >= t0) & (r < t1)]) for _, t0, t1 in segs]
    print(f"{'ECG reference':34s} {len(r):6d} {'':>5s} {'':>5s}  " + " ".join(f"{v:7.1f}" for v in ecg))
    for name, b in dets.items():
        se, pr = aligned_score(r, b)
        vals = []
        for _, t0, t1 in segs:
            bs = b[(b >= t0) & (b < t1)]
            _, v = reject_intervals(bs)
            vals.append(rmssd(bs, v))
        print(f"{name:34s} {len(b):6d} {se:5.0%} {pr:5.0%}  " + " ".join(f"{v:7.1f}" for v in vals))
    print("\nRMSSD for PPG detectors is after interval rejection (0.33-1.5 s, 20% from local median).")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["S1"]))
