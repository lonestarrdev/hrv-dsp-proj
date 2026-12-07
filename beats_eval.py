"""Check PPG beat detectors against DaLiA's corrected ECG R-peaks.

Minimal evaluation to develop beats.py; the full evaluation (Bland-Altman, HRV metrics)
belongs in eval.py / hrv.py.

Matching: the PPG beat lags the R-peak by the pulse transit time (PTT), so timestamps are
not compared directly. The PTT is estimated per recording as the median delay from each
PPG beat back to the previous R-peak, then each R-peak is matched one-to-one to the nearest
PPG beat within +/- tol of (R-peak + PTT).

CAVEAT (found on S1): the wrist (E4) and chest (RespiBAN) clocks in SX.pkl are only
synchronised to ~1 s, and the residual offset wanders through the recording (S1: PPG beats
trail R-peaks by ~1.46 s at the start, ~0.77 s at the end, not linear in between). The
single global lag below therefore under-reports sensitivity/precision/IBI error outside the
clean stretches. RMSSD comparisons per activity do not need beat matching and are valid.

Usage: python beats_eval.py [S1 S2 ...]
"""
from __future__ import annotations

import sys

import numpy as np

from autocorr_hr import bandpass
from beats import MAX_IBI_S, MIN_IBI_S, detect_beats, detect_beats_matched, reject_intervals
from load import ACTIVITIES, FS, load_subject


def estimate_ptt(r_t: np.ndarray, b_t: np.ndarray) -> float:
    i = np.searchsorted(r_t, b_t) - 1
    ok = i >= 0
    d = b_t[ok] - r_t[i[ok]]
    d = d[(d > 0.05) & (d < 0.6)]
    return float(np.median(d))


def match(r_t: np.ndarray, b_t: np.ndarray, ptt: float, tol: float = 0.15) -> np.ndarray:
    """m[i] = index of the PPG beat matched to R-peak i, or -1."""
    m = np.full(len(r_t), -1)
    used = np.zeros(len(b_t), bool)
    exp = r_t + ptt
    j = np.searchsorted(b_t, exp)
    for i, (e, jj) in enumerate(zip(exp, j)):
        best, bd = -1, tol
        for k in (jj - 1, jj):
            if 0 <= k < len(b_t) and not used[k] and abs(b_t[k] - e) <= bd:
                best, bd = k, abs(b_t[k] - e)
        if best >= 0:
            m[i] = best
            used[best] = True
    return m


S1_CLEAN = [(100, 700), (8260, 8980)]  # S1 sitting / working, offset recoverable per minute


def aligned_score(r_t: np.ndarray, b_t: np.ndarray, blocks=S1_CLEAN, tol: float = 0.1,
                  lags: np.ndarray = np.arange(-0.5, 3.0, 0.004)) -> tuple[float, float]:
    """Sensitivity / precision with the ECG->PPG delay re-estimated every minute.

    Prototype of the re-alignment needed for this data: each 60 s block gets the delay that
    matches the most beats within 50 ms. No smoothness constraint yet, so it is only
    trustworthy on clean stretches (`blocks`); in motion it can jump by a whole beat.
    """
    tp = nr = nb = 0
    for t0, t1 in blocks:
        for a in range(int(t0), int(t1), 60):
            rs = r_t[(r_t >= a) & (r_t < a + 60)]
            bb = b_t[(b_t >= a - 1) & (b_t < a + 63)]
            if len(rs) == 0 or len(bb) == 0:
                continue
            sc = [np.mean(np.min(np.abs(bb[None, :] - (rs[:, None] + L)), 1) < 0.05) for L in lags]
            L = lags[int(np.argmax(sc))]
            bs = b_t[(b_t >= a + L) & (b_t < a + 60 + L)]
            m = match(rs, bs, L, tol)
            tp += int((m >= 0).sum()); nr += len(rs); nb += len(bs)
    return tp / max(nr, 1), tp / max(nb, 1)


def rmssd(t: np.ndarray, valid_ibi: np.ndarray | None = None) -> float:
    ibi = np.diff(t)
    v = (ibi >= MIN_IBI_S) & (ibi <= MAX_IBI_S) if valid_ibi is None else valid_ibi
    d = np.diff(ibi)
    ok = v[1:] & v[:-1]
    return float(np.sqrt(np.mean(d[ok] ** 2)) * 1000) if ok.sum() >= 5 else np.nan


def score(r_t, b_t, ptt, t0, t1):
    rs = r_t[(r_t >= t0) & (r_t < t1)]
    bs = b_t[(b_t >= t0 + ptt) & (b_t < t1 + ptt)]
    m = match(rs, bs, ptt)
    tp = int((m >= 0).sum())
    sens = tp / max(len(rs), 1)
    prec = tp / max(len(bs), 1)
    # interval error on consecutive R-peaks matched to consecutive PPG beats
    ok = (m[:-1] >= 0) & (m[1:] >= 0) & (m[1:] - m[:-1] == 1)
    rr = np.diff(rs)[ok]
    pp = (bs[m[1:][ok]] - bs[m[:-1][ok]])
    ibi_mae = float(np.mean(np.abs(pp - rr)) * 1000) if ok.any() else np.nan
    _, v = reject_intervals(bs) if len(bs) > 3 else (None, None)
    return dict(sens=sens, prec=prec, ibi_mae=ibi_mae,
                rmssd_ecg=rmssd(rs), rmssd_ppg=rmssd(bs, v), rmssd_ppg_raw=rmssd(bs))


def logan_troughs(bvp: np.ndarray, fs: float) -> np.ndarray:
    """Logan's original detector: every strict local min of the 0.5-2 Hz signal."""
    x = bandpass(bvp, fs, 0.5, 2.0)
    i = np.flatnonzero((x[1:-1] < x[:-2]) & (x[1:-1] < x[2:])) + 1
    return i / fs


def run(sid: str) -> None:
    s = load_subject(sid)
    fs = FS["bvp"]
    x = bandpass(s.bvp, fs)
    r_t = s.rpeak_times
    slope = detect_beats(x, fs, "slope", prefiltered=True)
    dets = {
        "logan_trough": logan_troughs(s.bvp, fs),
        "trough": detect_beats(x, fs, "trough", prefiltered=True),
        "slope": slope,
        "matched": detect_beats_matched(x, fs, prefiltered=True, seed_beats=slope),
    }
    segs = [(a, t0, t1) for a, t0, t1 in s.segments() if a != 0]

    print(f"\n=== {sid} ===  sens / prec / IBI MAE ms / RMSSD ms (ECG | PPG cleaned | PPG raw)")
    for name, b_t in dets.items():
        ptt = estimate_ptt(r_t, b_t)
        print(f"\n[{name}]  {len(b_t)} beats, PTT {ptt * 1000:.0f} ms")
        print(f"{'activity':>13s} {'sens':>5s} {'prec':>5s} {'IBIerr':>6s} {'RMSSD ECG':>9s} {'PPG':>6s} {'raw':>6s}")
        for a, t0, t1 in segs + [(None, 0, s.duration_s)]:
            r = score(r_t, b_t, ptt, t0, t1)
            nm = "ALL" if a is None else ACTIVITIES[a]
            print(f"{nm:>13s} {r['sens']:5.0%} {r['prec']:5.0%} {r['ibi_mae']:6.1f} "
                  f"{r['rmssd_ecg']:9.1f} {r['rmssd_ppg']:6.1f} {r['rmssd_ppg_raw']:6.1f}")


if __name__ == "__main__":
    for sid in (sys.argv[1:] or ["S1"]):
        run(sid)
