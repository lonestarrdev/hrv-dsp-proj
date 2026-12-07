"""Score the autocorrelation HR baseline (autocorr_hr.py) against DaLiA ECG ground truth.

DaLiA 'label' is ECG heart rate on 8 s windows with a 2 s shift starting at t=0, which is
exactly the windowing autocorr_hr uses, so estimates and labels pair up one-to-one.

Usage: python hr_baseline_eval.py [S1 S2 ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from autocorr_hr import autocorr_hr, bandpass, FS_BVP
from load import ACTIVITIES, LABEL_STEP_S, LABEL_WIN_S, load_subject

HERE = Path(__file__).resolve().parent

# Logan's BVP.csv is S1's raw E4 export; sample i of S1.pkl BVP == BVP.csv sample i + 8309
# (verified exact match at start, middle and end of the recording).
LOGAN_CSV_OFFSET = 8309
LOGAN_EXCERPT_CSV = (19999, 30000)  # MATLAB Xraw(2e4:3e4), 0-based half-open


def evaluate(sid: str, plot: bool = True) -> dict:
    s = load_subject(sid)
    x = bandpass(s.bvp, FS_BVP)
    tr = autocorr_hr(x, FS_BVP, win_s=LABEL_WIN_S, step_s=LABEL_STEP_S)
    n = min(len(tr.hr_bpm), len(s.label_hr))
    est, ref, t = tr.hr_bpm[:n], s.label_hr[:n], s.label_t[:n]
    act = s.activity_at(t)
    err = est - ref

    print(f"\n{sid}: {n} windows, {np.mean(np.isnan(est)):.1%} with no estimate")
    print(f"{'activity':>13s} {'n':>5s} {'ECG HR':>7s} {'MAE':>6s} {'bias':>6s} {'<=10bpm':>8s}")
    rows = {}
    for a in list(ACTIVITIES) + [None]:
        m = np.ones(n, bool) if a is None else (act == a)
        ok = m & ~np.isnan(est)
        if not m.any():
            continue
        e = err[ok]
        rows[a] = dict(n=int(m.sum()), hr=float(np.median(ref[m])), mae=float(np.mean(np.abs(e))),
                       bias=float(np.median(e)), within10=float(np.mean(np.abs(e) <= 10)))
        name = "ALL" if a is None else ACTIVITIES[a]
        r = rows[a]
        print(f"{name:>13s} {r['n']:5d} {r['hr']:7.1f} {r['mae']:6.1f} {r['bias']:+6.1f} {r['within10']:8.0%}")

    if sid == "S1":
        t0 = (LOGAN_EXCERPT_CSV[0] - LOGAN_CSV_OFFSET) / FS_BVP
        t1 = (LOGAN_EXCERPT_CSV[1] - LOGAN_CSV_OFFSET) / FS_BVP
        m = (t - LABEL_WIN_S / 2 >= t0) & (t + LABEL_WIN_S / 2 <= t1)
        print(f"\nLogan's excerpt = S1 protocol time {t0:.1f}-{t1:.1f} s "
              f"({ACTIVITIES[int(np.bincount(act[m]).argmax())]})")
        print(f"  ECG HR (label) median {np.median(ref[m]):.1f} bpm, range {ref[m].min():.1f}-{ref[m].max():.1f}")
        print(f"  ACF port       median {np.nanmedian(est[m]):.1f} bpm, MAE {np.nanmean(np.abs(err[m])):.1f} bpm")

    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(13, 4.5))
        for a, ts, te in s.segments():
            if a != 0:
                ax.axvspan(ts, te, color="C%d" % (a % 10), alpha=0.08)
                ax.text((ts + te) / 2, 182, ACTIVITIES[a], ha="center", fontsize=8)
        ax.plot(t, ref, "k-", lw=1, label="ECG (DaLiA label)")
        ax.plot(t, est, ".", ms=2, color="C3", alpha=0.6, label="ACF baseline (wrist PPG)")
        ax.set_ylim(30, 190)
        ax.set_xlabel("time, s")
        ax.set_ylabel("HR, bpm")
        ax.set_title(f"{sid}: autocorrelation HR baseline vs ECG, MAE {rows[None]['mae']:.1f} bpm")
        ax.legend(loc="upper right")
        fig.tight_layout()
        out = HERE / f"hr_baseline_{sid}.png"
        fig.savefig(out, dpi=130)
        print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    for sid in (sys.argv[1:] or ["S1"]):
        evaluate(sid)
