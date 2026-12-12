"""hrv metrics from beat times (s): time domain, lomb-scargle lf/hf, poincare sd1/sd2
pass the valid mask from beats.reject_intervals so bad intervals are skipped"""
import numpy as np
from scipy.signal import lombscargle


def _intervals(beat_t, valid=None):
    beat_t = np.asarray(beat_t, dtype=float)
    ibi = np.diff(beat_t)
    if valid is None:
        valid = (ibi >= 0.33) & (ibi <= 1.5)
    return beat_t[1:], ibi, np.asarray(valid, dtype=bool)


def time_domain(beat_t, valid=None):
    """mean nn, sdnn, rmssd (ms), pnn50 (%) using only valid intervals and valid neighbour pairs"""
    _, ibi, v = _intervals(beat_t, valid)
    nn = ibi[v] * 1000
    pair = v[1:] & v[:-1]
    d = np.diff(ibi)[pair] * 1000
    if nn.size < 5 or d.size < 5:
        return dict(mean_nn=np.nan, sdnn=np.nan, rmssd=np.nan, pnn50=np.nan, n_nn=int(nn.size))
    return dict(mean_nn=nn.mean(), sdnn=nn.std(ddof=1), rmssd=np.sqrt(np.mean(d ** 2)),
                pnn50=100 * np.mean(np.abs(d) > 50), n_nn=int(nn.size))


def freq_domain(beat_t, valid=None, min_len_s=120.0):
    """lf (0.04-0.15 hz), hf (0.15-0.4 hz) power in ms^2 and lf/hf, from a lomb-scargle spectrum
    of the uneven nn series; spectrum scaled so it integrates to the nn variance. nan if < min_len_s"""
    t, ibi, v = _intervals(beat_t, valid)
    t, nn = t[v], ibi[v] * 1000
    nan = dict(lf=np.nan, hf=np.nan, lf_hf=np.nan)
    if nn.size < 20 or t[-1] - t[0] < min_len_s:
        return nan
    f = np.arange(0.0033, 0.5, 0.001)
    p = lombscargle(t, nn - nn.mean(), 2 * np.pi * f)
    total = np.trapz(p, f)
    if total <= 0:
        return nan
    psd = p * nn.var() / total
    lf = np.trapz(psd[(f >= 0.04) & (f < 0.15)], f[(f >= 0.04) & (f < 0.15)])
    hf = np.trapz(psd[(f >= 0.15) & (f < 0.4)], f[(f >= 0.15) & (f < 0.4)])
    return dict(lf=lf, hf=hf, lf_hf=lf / hf if hf > 0 else np.nan)


def poincare(beat_t, valid=None):
    """sd1 (short-term) and sd2 (long-term) in ms from successive valid interval pairs"""
    _, ibi, v = _intervals(beat_t, valid)
    pair = v[1:] & v[:-1]
    x, y = ibi[:-1][pair] * 1000, ibi[1:][pair] * 1000
    if x.size < 5:
        return dict(sd1=np.nan, sd2=np.nan)
    return dict(sd1=np.std((y - x) / np.sqrt(2), ddof=1), sd2=np.std((y + x) / np.sqrt(2), ddof=1))


def hrv_all(beat_t, valid=None):
    """every metric above in one dict"""
    return {**time_domain(beat_t, valid), **freq_domain(beat_t, valid), **poincare(beat_t, valid)}
