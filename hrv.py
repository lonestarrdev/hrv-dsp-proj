"""hrv metrics from beat times (s): time domain, lomb-scargle lf/hf, poincare
pass the valid mask from beats.reject_intervals so bad intervals get skipped"""
import numpy as np
from scipy.signal import lombscargle


def intervals(beat_t, valid=None):
    beat_t = np.asarray(beat_t, dtype=float)
    ibi = np.diff(beat_t)
    if valid is None:
        valid = (ibi >= 0.33) & (ibi <= 1.5)
    return beat_t[1:], ibi, np.asarray(valid, dtype=bool)


def time_domain(beat_t, valid=None):
    """mean nn, sdnn, rmssd in ms and pnn50 in %"""
    _, ibi, v = intervals(beat_t, valid)
    nn = ibi[v] * 1000
    # successive differences only where both intervals are valid
    d = np.diff(ibi)[v[1:] & v[:-1]] * 1000
    if len(nn) < 5 or len(d) < 5:
        return dict(mean_nn=np.nan, sdnn=np.nan, rmssd=np.nan, pnn50=np.nan, n_nn=len(nn))
    return dict(mean_nn=nn.mean(), sdnn=nn.std(ddof=1), rmssd=np.sqrt(np.mean(d ** 2)),
                pnn50=100 * np.mean(np.abs(d) > 50), n_nn=len(nn))


def freq_domain(beat_t, valid=None, min_len_s=120.0):
    """lf (0.04-0.15 hz) and hf (0.15-0.4 hz) power in ms^2, nan if shorter than 2 min
    lomb-scargle since the nn series isn't evenly sampled"""
    t, ibi, v = intervals(beat_t, valid)
    t, nn = t[v], ibi[v] * 1000
    nan = dict(lf=np.nan, hf=np.nan, lf_hf=np.nan)
    if len(nn) < 20 or t[-1] - t[0] < min_len_s:
        return nan
    f = np.arange(0.0033, 0.5, 0.001)
    p = lombscargle(t, nn - nn.mean(), 2 * np.pi * f)
    total = np.trapz(p, f)
    if total <= 0:
        return nan
    p = p * nn.var() / total  # scale so the whole spectrum adds up to the nn variance
    lo, hi = (f >= 0.04) & (f < 0.15), (f >= 0.15) & (f < 0.4)
    lf, hf = np.trapz(p[lo], f[lo]), np.trapz(p[hi], f[hi])
    return dict(lf=lf, hf=hf, lf_hf=lf / hf if hf > 0 else np.nan)


def poincare(beat_t, valid=None):
    """sd1 (short term) and sd2 (long term) in ms"""
    _, ibi, v = intervals(beat_t, valid)
    pair = v[1:] & v[:-1]
    x, y = ibi[:-1][pair] * 1000, ibi[1:][pair] * 1000
    if len(x) < 5:
        return dict(sd1=np.nan, sd2=np.nan)
    return dict(sd1=np.std((y - x) / np.sqrt(2), ddof=1), sd2=np.std((y + x) / np.sqrt(2), ddof=1))


def hrv_all(beat_t, valid=None):
    return {**time_domain(beat_t, valid), **freq_domain(beat_t, valid), **poincare(beat_t, valid)}
