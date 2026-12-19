"""run every subject x cleaning method x detector x activity and compare against the ecg
usage: python run_all.py [-j JOBS] [S1 S2 ...], writes results/results.csv and prints a summary
-j runs that many subjects at once (each needs ~1.5 GB of memory)"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from autocorr_hr import bandpass
from beats import detect_beats, detect_troughs_safe, reject_intervals
from beats_eval import score
from hrv import hrv_all
from lms import lms_clean, rls_clean
from load import ACTIVITIES, load_subject
from ssa import ssa_clean

FS = 64.0
OUT = Path(__file__).resolve().parent / "results"
METRICS = ["mean_nn", "sdnn", "rmssd", "pnn50", "lf", "hf", "lf_hf", "sd1", "sd2"]


def cleaned_signals(s):
    """every cleaning method: band-pass only, nlms, rls, ssa"""
    acc = s.acc_wrist_64()
    return {"bandpass": bandpass(s.bvp, FS), "nlms": lms_clean(s.bvp, acc, FS),
            "rls": rls_clean(s.bvp, acc, FS), "ssa": ssa_clean(s.bvp, acc, FS)}


def upslope(x):
    return detect_beats(x, FS, "slope", prefiltered=True)


def troughs(x):
    return detect_troughs_safe(x, FS, prefiltered=True)


DETECTORS = {"upslope": upslope, "troughs": troughs}


def hr_error(beat_t, valid, label_t, label_hr):
    """mean |ppg hr - ecg hr| over dalia's 8 s label windows, plus the fraction of windows with a beat"""
    t_end = beat_t[1:][valid]
    hr = 60.0 / np.diff(beat_t)[valid]
    errs = []
    for t, ref in zip(label_t, label_hr):
        w = hr[(t_end >= t - 4) & (t_end < t + 4)]
        errs.append(abs(w.mean() - ref) if len(w) else np.nan)
    errs = np.array(errs)
    if np.all(np.isnan(errs)):
        return np.nan, 0.0
    return np.nanmean(errs), np.mean(~np.isnan(errs))


def evaluate(s, signals):
    """one row per method x detector x activity segment"""
    r = s.rpeak_times
    rows = []
    for method, x in signals.items():
        for det, fn in DETECTORS.items():
            b = fn(x)
            for act, t0, t1 in s.segments():
                if act == 0:  # skip transients
                    continue
                rs = r[(r >= t0) & (r < t1)]
                bs = b[(b >= t0) & (b < t1)]
                if len(bs) < 10:
                    continue
                _, valid = reject_intervals(bs)
                _, vr = reject_intervals(rs)  # same rejection on the ecg so ectopic beats don't inflate the reference
                ecg = hrv_all(rs, vr)
                ppg = hrv_all(bs, valid)
                lm = (s.label_t >= t0 + 4) & (s.label_t <= t1 - 4)
                hr_mae, hr_cov = hr_error(bs, valid, s.label_t[lm], s.label_hr[lm])
                sens, prec = score(r, b, t0, t1)
                row = dict(subject=s.sid, method=method, detector=det, activity=ACTIVITIES[act],
                           minutes=(t1 - t0) / 60, n_ecg=len(rs), n_ppg=len(bs),
                           valid_frac=valid.mean(), sens=sens, prec=prec, hr_mae=hr_mae, hr_cov=hr_cov)
                for m in METRICS:
                    row[m + "_ecg"] = ecg[m]
                    row[m + "_ppg"] = ppg[m]
                rows.append(row)
    return rows


def summary(df):
    """median over subjects per detector x activity x method"""
    df = df.assign(rmssd_err=(df.rmssd_ppg - df.rmssd_ecg).abs(),
                   rmssd_rel=(df.rmssd_ppg - df.rmssd_ecg).abs() / df.rmssd_ecg)
    cols = ["rmssd_err", "rmssd_rel", "hr_mae", "sens", "prec", "valid_frac"]
    return df.groupby(["detector", "activity", "method"])[cols].median().round(3)


def run_subject(sid):
    s = load_subject(sid)
    rows = evaluate(s, cleaned_signals(s))
    print(sid, "done", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("subjects", nargs="*", default=[f"S{i}" for i in range(1, 16)])
    ap.add_argument("-j", "--jobs", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    with Pool(args.jobs) as pool:
        parts = pool.map(run_subject, args.subjects, chunksize=1)
    df = pd.DataFrame([r for part in parts for r in part])
    df.to_csv(OUT / "results.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary(df).to_string())
