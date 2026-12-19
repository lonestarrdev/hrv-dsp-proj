"""adaptive noise cancellation for wrist ppg (nlms, rls), the wrist acc is the noise reference and the
filter's error is the cleaned ppg

filters:  lms_clean / rls_clean(ppg, acc, fs) return a cleaned ppg, same length and rate as ssa_clean
analysis: python lms.py [-j JOBS] [S1 S2 ...] measures how much of the ppg the acc can explain at all (the ceiling for
          any linear canceller) and sweeps the nlms settings, writes results/anc_ceiling.csv and nlms_sweep.csv"""
from pathlib import Path

import numpy as np
from scipy.signal import csd

from autocorr_hr import bandpass

try:
    from numba import njit
except ImportError:
    def njit(f):
        return f

FS = 64.0
OUT = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------- filters

def prep(ppg, acc, fs):
    # band-pass everything and z-score so mu means the same thing for every subject
    n = min(len(ppg), len(acc))
    d = bandpass(np.asarray(ppg, dtype=float)[:n], fs)
    u = np.column_stack([bandpass(a, fs) for a in np.asarray(acc, dtype=float)[:n].T])
    scale = np.std(d)
    return d / scale, u / (np.std(u, axis=0) + 1e-12), scale


@njit
def _nlms(d, u, n_taps, mu, eps):
    n, c = u.shape
    half = n_taps // 2
    w = np.zeros(n_taps * c)
    x = np.zeros(n_taps * c)
    e = np.zeros(n)
    for i in range(n):
        # taps centred on sample i so the filter can lead or lag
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
    """multichannel nlms, eps defaults to the average input power so a quiet acc can't blow it up"""
    u = np.asarray(u, dtype=float)
    if u.ndim == 1:
        u = u[:, None]
    if eps is None:
        eps = n_taps * float(np.sum(np.mean(u ** 2, axis=0)))
    return _nlms(np.asarray(d, dtype=float), np.ascontiguousarray(u), int(n_taps), float(mu), float(eps))


@njit
def _rls(d, u, n_taps, lam, delta):
    n, c = u.shape
    half = n_taps // 2
    m_all = n_taps * c
    w = np.zeros(m_all)
    x = np.zeros(m_all)
    P = np.eye(m_all) / delta
    e = np.zeros(n)
    for i in range(n):
        for ch in range(c):
            for k in range(n_taps):
                j = i + half - k
                x[ch * n_taps + k] = u[j, ch] if 0 <= j < n else 0.0
        px = P @ x
        g = px / (lam + x @ px)
        e[i] = d[i] - w @ x
        w += g * e[i]
        P = (P - np.outer(g, px)) / lam
        # keep P symmetric; the trace cap is only a safety net now, the dither in rls() is what keeps P bounded
        P = 0.5 * (P + P.T)
        tr = np.trace(P)
        if tr > m_all / delta:
            P *= (m_all / delta) / tr
    return e


def rls(d, u, n_taps=16, lam=0.999, delta=1.0, dither=0.1, seed=0):
    """multichannel rls, same taps as nlms, lam 0.999 is ~15 s memory at 64 hz
    the band-passed acc has no energy above 8 hz, so most tap directions are never excited and P winds up
    (trace -> 1e13); a little white noise on the reference (dither x std) keeps every direction excited"""
    u = np.asarray(u, dtype=float)
    if u.ndim == 1:
        u = u[:, None]
    if dither:
        u = u + dither * np.std(u, axis=0) * np.random.default_rng(seed).standard_normal(u.shape)
    return _rls(np.asarray(d, dtype=float), np.ascontiguousarray(u), int(n_taps), float(lam), float(delta))


def lms_clean(ppg, acc, fs=64.0, n_taps=16, mu=0.01):
    """band-pass, then remove whatever the acc predicts (nlms), acc is (n, 3) at the ppg rate"""
    d, u, scale = prep(ppg, acc, fs)
    return nlms(d, u, n_taps, mu) * scale


def rls_clean(ppg, acc, fs=64.0, n_taps=16, lam=0.999):
    """same as lms_clean but with rls"""
    d, u, scale = prep(ppg, acc, fs)
    return rls(d, u, n_taps, lam) * scale


# ---------------------------------------------------------------- ceiling analysis
# the best possible linear canceller (any taps, non-causal) can only remove the ppg power that is coherent
# with the acc, so the multiple coherence between them is an upper bound for nlms and rls

BAND = (0.5, 4.0)  # hz, where the pulse and the motion artifact both live
NPER = 512         # 8 s welch windows


def spec_mat(d, U):
    """welch auto/cross spectra: ppg power, acc cross-spectral matrix, acc-to-ppg cross spectra"""
    f, Sdd = csd(d, d, FS, nperseg=NPER)
    p = U.shape[1]
    Suu = np.zeros((len(f), p, p), complex)
    Sud = np.zeros((len(f), p), complex)
    for i in range(p):
        Sud[:, i] = csd(U[:, i], d, FS, nperseg=NPER)[1]
        for j in range(p):
            Suu[:, i, j] = csd(U[:, i], U[:, j], FS, nperseg=NPER)[1]
    return f, Sdd.real, Suu, Sud


def predictable_frac(d, U):
    """fraction of ppg power in BAND explained by the best (non-causal, infinite-tap) linear filter of U"""
    f, Sdd, Suu, Sud = spec_mat(d, U)
    k = (f >= BAND[0]) & (f <= BAND[1])
    g2 = np.array([np.real(np.conj(Sud[i]) @ np.linalg.solve(Suu[i] + 1e-12 * np.eye(len(Sud[i])), Sud[i]))
                   for i in np.flatnonzero(k)]) / Sdd[k]
    return float(np.sum(np.clip(g2, 0, 1) * Sdd[k]) / np.sum(Sdd[k]))


def band_power(x):
    f, S = csd(x, x, FS, nperseg=NPER)
    k = (f >= BAND[0]) & (f <= BAND[1])
    return np.sum(S.real[k])


def extended(u):
    """acc + magnitude + squares (nonlinear terms), each band-passed and z-scored"""
    mag = np.linalg.norm(u, axis=1, keepdims=True)
    X = np.column_stack([u, mag, u ** 2])
    X = np.column_stack([bandpass(c, FS) for c in X.T])
    return X / (X.std(0) + 1e-12)


def analyse_subject(sid):
    """per activity segment (>= 60 s): the ceiling, a chance level (acc shifted in time) and what nlms
    removes; plus beat/rmssd scores for each nlms setting. returns (ceiling_rows, sweep_rows)"""
    from beats import detect_beats, reject_intervals
    from beats_eval import score
    from hrv import time_domain
    from load import ACTIVITIES, load_subject

    s = load_subject(sid)
    d, u, _ = prep(s.bvp, s.acc_wrist_64(), FS)
    ux = extended(u)
    shift = len(d) // 3  # circular shift -> null (chance) level of the coherence estimate
    cleaned = {"bandpass": d}
    for mu in (0.01, 0.05, 0.2):
        cleaned[f"nlms mu={mu}"] = nlms(d, u, 16, mu)
    cleaned["nlms mu=0.05 64taps"] = nlms(d, u, 64, 0.05)
    cleaned["nlms mu=0.05 ext-ref"] = nlms(d, ux, 16, 0.05)
    beats = {k: detect_beats(x, FS, "slope", prefiltered=True) for k, x in cleaned.items()}
    r = s.rpeak_times

    rows, sweep = [], []
    for act, t0, t1 in s.segments(min_len_s=60):
        if act == 0:
            continue
        i0, i1 = int(t0 * FS), int(t1 * FS)
        ds = d[i0:i1]
        row = dict(subject=sid, activity=ACTIVITIES[act], minutes=(t1 - t0) / 60,
                   acc_ceiling=predictable_frac(ds, u[i0:i1]),
                   acc_null=predictable_frac(ds, np.roll(u, shift, 0)[i0:i1]),
                   ext_ceiling=predictable_frac(ds, ux[i0:i1]),
                   ext_null=predictable_frac(ds, np.roll(ux, shift, 0)[i0:i1]))
        for k in ("nlms mu=0.01", "nlms mu=0.05", "nlms mu=0.2"):
            row["removed " + k] = 1 - band_power(cleaned[k][i0:i1]) / band_power(ds)
        rows.append(row)

        rs = r[(r >= t0) & (r < t1)]
        _, vr = reject_intervals(rs)
        ref = time_domain(rs, vr)["rmssd"]
        for k, b in beats.items():
            bs = b[(b >= t0) & (b < t1)]
            if len(bs) < 10:
                continue
            _, v = reject_intervals(bs)
            sens, prec = score(r, b, t0, t1)
            sweep.append(dict(subject=sid, activity=ACTIVITIES[act], method=k, sens=sens, prec=prec,
                              rmssd_err=abs(time_domain(bs, v)["rmssd"] - ref)))
    return rows, sweep


def _analyse(sid):
    out = analyse_subject(sid)
    print(sid, "done", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    from multiprocessing import Pool

    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("subjects", nargs="*", default=[f"S{i}" for i in range(1, 16)])
    ap.add_argument("-j", "--jobs", type=int, default=1)
    args = ap.parse_args()
    with Pool(args.jobs) as pool:
        parts = pool.map(_analyse, args.subjects, chunksize=1)
    rows = [r for a, _ in parts for r in a]
    sweep = [r for _, b in parts for r in b]

    OUT.mkdir(exist_ok=True)
    df, h = pd.DataFrame(rows), pd.DataFrame(sweep)
    df.to_csv(OUT / "anc_ceiling.csv", index=False)
    h.to_csv(OUT / "nlms_sweep.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.groupby("activity").median(numeric_only=True).drop(columns="minutes").round(3).to_string())
    print(h.groupby(["activity", "method"])[["sens", "prec", "rmssd_err"]].median().round(3).to_string())
