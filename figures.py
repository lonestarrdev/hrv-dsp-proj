"""report figures and tables from results/results.csv (run run_all.py first)
figures go to figures/, the hrv tables to results/hrv_metrics_table.* and results/hrv_correlation.*
usage: python figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

from autocorr_hr import autocorr_hr, bandpass
from beats import detect_troughs_safe
from beats_eval import best_lag
from lms import lms_clean
from load import load_subject

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"bandpass": "#257de0", "nlms": "#f47230", "rls": "#00b894", "ssa": "#f2a600"}
NAMES = {"bandpass": "band-pass only", "nlms": "NLMS", "rls": "RLS", "ssa": "SSA"}
DET_COLORS = {"upslope": "#257de0", "troughs": "#f47230"}
CALM = ["sitting", "working", "driving", "lunch"]
MOTION = ["table_soccer", "cycling", "walking", "stairs"]
GROUP_COLORS = {"calm": "#257de0", "motion": "#f47230"}
ACTS = CALM + MOTION
ACT_LABELS = ["sitting", "working", "driving", "lunch", "table\nsoccer", "cycling", "walking", "stairs"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def median_iqr_panel(ax, df, groups, colors, names, value, ylabel, pct=False):
    # median over subjects (dot) and iqr (line), one dot per group side by side
    w = 0.22 if len(groups) > 2 else 0.18
    for gi, g in enumerate(groups):
        x = np.arange(len(ACTS)) + (gi - (len(groups) - 1) / 2) * w
        q = [df[(df.group == g) & (df.activity == a)][value].quantile([0.25, 0.5, 0.75]) for a in ACTS]
        lo, med, hi = (np.array([qq.iloc[i] for qq in q]) for i in range(3))
        k = 100 if pct else 1
        ax.vlines(x, lo * k, hi * k, color=colors[g], linewidth=2, alpha=0.45)
        ax.plot(x, med * k, "o", ms=6, color=colors[g], mec="white", mew=1.2, label=names[g], zorder=3)
    ax.set_xticks(np.arange(len(ACTS)), ACT_LABELS)
    ax.set_ylabel(ylabel)
    ax.axvspan(3.5, 7.5, color="#f9f9f9", zorder=0)
    ax.set_xlim(-0.5, len(ACTS) - 0.5)


def fig_methods(df):
    d = df[df.detector == "upslope"].assign(group=lambda x: x.method)
    methods = [m for m in COLORS if m in d.method.unique()]
    n = d.subject.nunique()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    median_iqr_panel(axes[0], d, methods, COLORS, NAMES, "rmssd_err", "|RMSSD PPG - RMSSD ECG|, ms")
    axes[0].set_title("RMSSD error")
    median_iqr_panel(axes[1], d, methods, COLORS, NAMES, "hr_mae", "|HR PPG - HR ECG|, bpm")
    axes[1].set_title("Heart-rate error (8 s windows)")
    axes[0].legend(loc="upper left")
    for ax in axes:
        ax.text(5.5, ax.get_ylim()[1] * 0.97, "motion", ha="center", va="top", color=INK2, fontsize=8)
    fig.suptitle(f"Cleaning methods vs ECG, upslope detector (median and IQR over {n} subjects)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    save(fig, "methods_by_activity")


def fig_detectors(df):
    d = df[df.method == "bandpass"].assign(group=lambda x: x.detector)
    n = d.subject.nunique()
    names = {"upslope": "upslope (max slope)", "troughs": "troughs + safeguards"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    median_iqr_panel(axes[0], d, ["upslope", "troughs"], DET_COLORS, names, "rmssd_err",
                     "|RMSSD PPG - RMSSD ECG|, ms")
    axes[0].set_title("RMSSD error")
    median_iqr_panel(axes[1], d, ["upslope", "troughs"], DET_COLORS, names, "sens",
                     "ECG beats found by the PPG, %", pct=True)
    axes[1].set_title("Beats found (sensitivity)")
    axes[0].legend(loc="upper left")
    fig.suptitle(f"Beat detectors on the band-passed PPG (median and IQR over {n} subjects)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    save(fig, "detectors_by_activity")


def fig_walking(df, sid=None):
    # band-pass vs nlms ppg while walking with the ecg beats, plus the spectrum of both
    w = df[(df.activity == "walking") & (df.detector == "troughs")].pivot_table(
        index="subject", columns="method", values="hr_mae")
    sid = sid or (w.bandpass - w.nlms).idxmax()  # subject where nlms helped most
    s = load_subject(sid)
    acc = s.acc_wrist_64()
    x = bandpass(s.bvp, 64.0)[: len(acc)]
    y = lms_clean(s.bvp, acc, 64.0)
    seg = [(t0, t1) for a, t0, t1 in s.segments() if a == 7][0]
    i0, i1 = int(seg[0] * 64), int(seg[1] * 64)

    bx = detect_troughs_safe(x, 64.0, prefiltered=True)
    by = detect_troughs_safe(y, 64.0, prefiltered=True)
    a = seg[0] + 120
    r = s.rpeak_times
    lag = best_lag(r[(r >= a) & (r < a + 60)], by[(by >= a - 1) & (by < a + 63)])
    t0, t1 = a + 20, a + 32
    t = np.arange(len(x)) / 64.0
    m = (t >= t0) & (t < t1)
    sc = np.std(x[m])

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.grid(False)
    for k, (sig, bt, key) in enumerate([(x, bx, "bandpass"), (y, by, "nlms")]):
        off = -3.2 * k
        ax.plot(t[m], sig[m] / sc + off, color=COLORS[key], linewidth=1.2)
        bb = bt[(bt >= t0) & (bt < t1)]
        ax.plot(bb, np.interp(bb, t, sig) / sc + off, "v", ms=6, color=COLORS[key], mec="white", mew=0.8)
        ax.text(t1 + 0.15, off, f"{NAMES[key]}\n({len(bb)} beats)", color=INK, va="center", fontsize=8)
    for rr in r[(r + lag >= t0) & (r + lag < t1)] + lag:
        ax.axvline(rr, color=INK2, linewidth=0.6, linestyle=":", zorder=0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(t0, t1 + 2.2)
    ax.set_xlabel("time, s")
    ax.set_title(f"{sid}, walking: PPG with detected troughs (dotted = ECG beats, {len(r[(r + lag >= t0) & (r + lag < t1)])})")

    ax = axes[1]
    f, px = welch(x[i0:i1], 64, nperseg=1024)
    _, py = welch(y[i0:i1], 64, nperseg=1024)
    band = (f >= 0.3) & (f <= 4)
    hr = 1 / np.median(np.diff(r[(r >= seg[0]) & (r < seg[1])]))
    ax.semilogy(f[band], px[band], color=COLORS["bandpass"], linewidth=1.6, label=NAMES["bandpass"])
    ax.semilogy(f[band], py[band], color=COLORS["nlms"], linewidth=1.6, label=NAMES["nlms"])
    ax.axvline(hr, color=INK2, linewidth=0.8, linestyle="--")
    ax.text(hr, ax.get_ylim()[1], " heart rate (ECG)", color=INK2, fontsize=8, va="top")
    k = np.argmax(np.where((f > 0.6) & (f < hr - 0.3), px - py, -np.inf))
    ax.annotate("arm swing\n(removed by NLMS)", (f[k], px[k]), xytext=(0.38, px[k] / 300),
                color=INK2, fontsize=8, arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6))
    ax.set_xlabel("frequency, Hz")
    ax.set_ylabel("power")
    ax.set_title("Spectrum over the walking segment")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "walking_nlms_example")


def fig_hr_comparison(sid="S1", t0=180.0, t1=340.0):
    """python port of the hr plot in logan's DSP4810Final_algorithm.m: autocorrelation hr (8 s windows every
    2 s) vs beat-to-beat hr from the safeguarded troughs, same subject and stretch, with the ecg hr added"""
    s = load_subject(sid)
    i0, i1 = int(round(t0 * 64)), int(round(t1 * 64))
    x = bandpass(s.bvp, 64.0)[i0:i1]
    ta, hra = autocorr_hr(x, 64.0)
    tb = detect_troughs_safe(x, 64.0, prefiltered=True)
    r = s.rpeak_times[(s.rpeak_times >= t0 - 3) & (s.rpeak_times < t1)]
    r = r + best_lag(r, t0 + tb)  # the wrist pulse trails the chest ecg by ~1.5 s
    r = r[(r >= t0) & (r < t1)]

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(r[1:], 60 / np.diff(r), color=INK2, linewidth=1, label="ECG (R-R, shifted by the pulse delay)", zorder=1)
    ax.plot(t0 + tb[1:], 60 / np.diff(tb), color=DET_COLORS["troughs"], linewidth=1.2, label="PPG troughs (beat to beat)")
    ax.plot(t0 + ta, hra, "o-", ms=3.5, color=DET_COLORS["upslope"], linewidth=1.4, label="PPG autocorrelation (8 s windows)")
    ax.set_xlim(t0, t1)
    ax.set_xlabel("time, s")
    ax.set_ylabel("HR, bpm")
    ax.set_title(f"{sid}, sitting ({t0:.0f}-{t1:.0f} s): heart rate from the PPG vs ECG")
    ax.legend(loc="upper right", ncol=3)
    fig.tight_layout()
    save(fig, "hr_autocorr_vs_troughs")


def fig_bland_altman(df):
    # ppg vs ecg rmssd, one dot per subject x activity, calm and motion with their own bias and 95% limits
    up = df[df.detector == "upslope"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, method in zip(axes, ["bandpass", "nlms"]):
        d = up[up.method == method].dropna(subset=["rmssd_ppg", "rmssd_ecg"])
        for name, acts in (("calm", CALM), ("motion", MOTION)):
            g = d[d.activity.isin(acts)]
            avg = (g.rmssd_ppg + g.rmssd_ecg) / 2
            diff = g.rmssd_ppg - g.rmssd_ecg
            bias, sd = diff.mean(), diff.std()
            color = GROUP_COLORS[name]
            ax.scatter(avg, diff, s=22, color=color, edgecolor="white", linewidth=0.6,
                       label=f"{name} (n={len(g)})", zorder=3)
            ax.axhline(bias, color=color, linewidth=1.6)
            ax.axhline(bias + 1.96 * sd, color=color, linewidth=1, linestyle="--")
            ax.axhline(bias - 1.96 * sd, color=color, linewidth=1, linestyle="--")
            ax.text(1.01, bias, f"{name} bias {bias:+.0f}\nLoA {bias - 1.96 * sd:+.0f} to {bias + 1.96 * sd:+.0f}",
                    transform=ax.get_yaxis_transform(), color=INK, fontsize=7.5, va="center")
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=0)
        ax.set_title(NAMES[method])
        ax.set_xlabel("mean of PPG and ECG RMSSD, ms")
    axes[0].set_ylabel("PPG RMSSD - ECG RMSSD, ms")
    axes[0].legend(loc="upper left")
    fig.suptitle("Bland-Altman, RMSSD vs ECG (upslope detector, 15 subjects; solid = bias, dashed = 95% limits)",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.45)
    save(fig, "bland_altman_rmssd")


HRV_METRICS = [("mean_nn", "mean NN", "ms"), ("sdnn", "SDNN", "ms"), ("rmssd", "RMSSD", "ms"),
               ("pnn50", "pNN50", "%"), ("lf", "LF", "ms²"), ("hf", "HF", "ms²"),
               ("lf_hf", "LF/HF", ""), ("sd1", "SD1", "ms"), ("sd2", "SD2", "ms")]


def hrv_table(df):
    """median over subjects of |ppg - ecg| for every hrv metric, method and activity (upslope detector),
    with the median relative error in brackets"""
    up = df[df.detector == "upslope"]
    methods = [m for m in NAMES if m in up.method.unique()]  # picks up ssa once run_all has it
    rows = []
    for method in methods:
        d = up[up.method == method]
        for m, name, unit in HRV_METRICS:
            err = (d[m + "_ppg"] - d[m + "_ecg"]).abs()
            rel = err / d[m + "_ecg"].abs()
            row = {"method": method, "metric": name, "unit": unit}
            for a in ACTS:
                k = d.activity == a
                row[a] = f"{err[k].median():.3g} ({100 * rel[k].median():.0f}%)"
            rows.append(row)
    table = pd.DataFrame(rows)
    res = HERE / "results"
    table.to_csv(res / "hrv_metrics_table.csv", index=False)

    with open(res / "hrv_metrics_table.md", "w") as f:
        f.write("median over 15 subjects of |PPG - ECG|, with the median relative error in brackets. "
                "upslope detector. pNN50 error is in percentage points.\n")
        for method in methods:
            t = table[table.method == method]
            f.write(f"\n### {NAMES[method]}\n\n| metric | " + " | ".join(a.replace("_", " ") for a in ACTS) + " |\n")
            f.write("|---" * (len(ACTS) + 1) + "|\n")
            for _, r in t.iterrows():
                label = f"{r.metric} ({r.unit})" if r.unit else r.metric
                f.write(f"| {label} | " + " | ".join(r[a] for a in ACTS) + " |\n")
    print("wrote results/hrv_metrics_table.md and .csv")


def hrv_correlation(df):
    """pearson r between ppg and ecg for every hrv metric and method (upslope detector),
    one point per subject x activity, calm and motion pooled separately"""
    up = df[df.detector == "upslope"]
    methods = [m for m in NAMES if m in up.method.unique()]
    groups = (("calm", CALM), ("motion", MOTION), ("all", ACTS))
    rows = []
    for method in methods:
        d = up[up.method == method]
        for m, name, unit in HRV_METRICS:
            row = {"method": method, "metric": name}
            for g, acts in groups:
                pair = d.loc[d.activity.isin(acts), [m + "_ppg", m + "_ecg"]].dropna()
                row[g] = pair.corr().iloc[0, 1] if len(pair) >= 3 else np.nan
                row["n_" + g] = len(pair)
            rows.append(row)
    table = pd.DataFrame(rows)
    res = HERE / "results"
    table.to_csv(res / "hrv_correlation.csv", index=False)

    with open(res / "hrv_correlation.md", "w") as f:
        f.write("pearson r between PPG and ECG values, one point per subject x activity, upslope detector. "
                "n = number of subject x activity segments.\n")
        for method in methods:
            t = table[table.method == method]
            f.write(f"\n### {NAMES[method]}\n\n| metric | calm | motion | all |\n|---|---|---|---|\n")
            for _, r in t.iterrows():
                f.write(f"| {r.metric} | " + " | ".join(f"{r[g]:.2f} (n={r['n_' + g]})" for g, _ in groups) + " |\n")
    print("wrote results/hrv_correlation.md and .csv")


if __name__ == "__main__":
    df = pd.read_csv(HERE / "results" / "results.csv")
    df["rmssd_err"] = (df.rmssd_ppg - df.rmssd_ecg).abs()
    fig_methods(df)
    fig_detectors(df)
    fig_walking(df)
    fig_bland_altman(df)
    fig_hr_comparison()
    hrv_table(df)
    hrv_correlation(df)
