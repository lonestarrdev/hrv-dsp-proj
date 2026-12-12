"""run every subject x cleaning method x activity, compare ppg beats and hrv against the ecg
usage: python run_all.py [S1 S2 ...]   writes results/results.csv and prints a summary"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from autocorr_hr import bandpass
from beats import detect_beats, detect_troughs_safe, reject_intervals
from beats_eval import score
from hrv import hrv_all
from lms import lms_clean, rls_clean
from load import ACTIVITIES, load_subject

FS = 64.0
OUT = Path(__file__).resolve().parent / "results"
METRICS = ["mean_nn", "sdnn", "rmssd", "pnn50", "lf", "hf", "lf_hf", "sd1", "sd2"]


def cleaned_signals(s):
    """every cleaning method we have; ssa joins automatically once ssa.py exists"""
    acc = s.acc_wrist_64()
    out = {"bandpass": bandpass(s.bvp, FS), "nlms": lms_clean(s.bvp, acc, FS), "rls": rls_clean(s.bvp, acc, FS)}
    try:
        from ssa import ssa_clean
        out["ssa"] = ssa_clean(s.bvp, acc, FS)
    except ImportError:
        pass
    return out


DETECTORS = {
    "upslope": lambda x: detect_beats(x, FS, "slope", prefiltered=True),
    "troughs": lambda x: detect_troughs_safe(x, FS, prefiltered=True),
}


def hr_error(beat_t, valid, label_t, label_hr):
    """mean |hr - ecg label| over dalia's 8 s windows, hr from the valid beat intervals in each window"""
    t_end = np.asarray(beat_t)[1:][valid]
    hr = 60.0 / np.diff(beat_t)[valid]
    c = np.r_[0, np.cumsum(hr)]
    lo, hi = np.searchsorted(t_end, label_t - 4), np.searchsorted(t_end, label_t + 4)
    n = hi - lo
    est = np.where(n > 0, (c[hi] - c[lo]) / np.maximum(n, 1), np.nan)
    err = np.abs(est - label_hr)
    return np.nanmean(err) if np.any(~np.isnan(err)) else np.nan, np.mean(n > 0)


def evaluate(s, signals, detectors=DETECTORS):
    """one row per method x detector x activity segment"""
    r = s.rpeak_times
    rows = []
    for method, x in signals.items():
        for det, fn in detectors.items():
            b = fn(x)
            for act, t0, t1 in s.segments():
                if act == 0:
                    continue
                rs, bs = r[(r >= t0) & (r < t1)], b[(b >= t0) & (b < t1)]
                if bs.size < 10:
                    continue
                _, valid = reject_intervals(bs)
                ecg, ppg = hrv_all(rs), hrv_all(bs, valid)
                lm = (s.label_t >= t0 + 4) & (s.label_t <= t1 - 4)
                hr_mae, hr_cov = hr_error(bs, valid, s.label_t[lm], s.label_hr[lm])
                sens, prec = score(r, b, t0, t1)
                row = dict(subject=s.sid, method=method, detector=det, activity=ACTIVITIES[act],
                           minutes=(t1 - t0) / 60, n_ecg=rs.size, n_ppg=bs.size,
                           valid_frac=valid.mean(), sens=sens, prec=prec, hr_mae=hr_mae, hr_cov=hr_cov)
                for m in METRICS:
                    row[f"{m}_ecg"], row[f"{m}_ppg"] = ecg[m], ppg[m]
                rows.append(row)
    return rows


def summary(df):
    """median over subjects of |rmssd error|, hr error, sens/prec, per activity x method x detector"""
    df = df.assign(rmssd_err=(df.rmssd_ppg - df.rmssd_ecg).abs(),
                   rmssd_rel=(df.rmssd_ppg - df.rmssd_ecg).abs() / df.rmssd_ecg)
    cols = ["rmssd_err", "rmssd_rel", "hr_mae", "sens", "prec", "valid_frac"]
    return df.groupby(["detector", "activity", "method"])[cols].median().round(3)


if __name__ == "__main__":
    sids = sys.argv[1:] or [f"S{i}" for i in range(1, 16)]
    OUT.mkdir(exist_ok=True)
    rows = []
    for sid in sids:
        s = load_subject(sid)
        rows += evaluate(s, cleaned_signals(s))
        print(f"{sid} done", flush=True)
        del s
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary(df).to_string())
