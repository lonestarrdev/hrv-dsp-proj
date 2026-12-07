"""PPG-DaLiA loader.

Reads SX.pkl (synchronised signals + labels, see PPG_FieldStudy_readme.pdf) and exposes
per-subject arrays plus per-(subject, activity) segments.

Sampling rates (readme III):
    wrist BVP 64 Hz, wrist ACC 32 Hz (in the .pkl: units of g; the raw ACC.csv is 1/64 g),
    wrist EDA/TEMP 4 Hz,
    chest ECG/ACC/RESP 700 Hz, activity 4 Hz, label = ECG HR on 8 s windows / 2 s shift.

The .pkl files are Python-2 pickles. They are loaded with a restricted unpickler that only
allows the numpy array-reconstruction functions, so a pickle cannot run arbitrary code.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

import os

# Folder containing S1/ ... S15/. Override with the DALIA_ROOT environment variable.
DATA_ROOT = Path(os.environ.get(
    "DALIA_ROOT", Path(__file__).resolve().parent / "data" / "raw" / "PPG_FieldStudy"))

FS = {"bvp": 64, "acc_wrist": 32, "eda_wrist": 4, "temp_wrist": 4, "ecg": 700,
      "acc_chest": 700, "resp": 700, "activity": 4}
LABEL_WIN_S, LABEL_STEP_S = 8.0, 2.0

ACTIVITIES = {0: "transient", 1: "sitting", 2: "stairs", 3: "table_soccer", 4: "cycling",
              5: "driving", 6: "lunch", 7: "walking", 8: "working"}

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global in pickle: {module}.{name}")


def _load_pkl(path: Path) -> dict:
    with open(path, "rb") as f:
        return _SafeUnpickler(f, encoding="latin1").load()


@dataclass
class Subject:
    sid: str
    bvp: np.ndarray            # (N,) 64 Hz
    acc_wrist: np.ndarray      # (M, 3) 32 Hz, units of g (verified: pkl == ACC.csv / 64)
    ecg: np.ndarray            # (K,) 700 Hz
    rpeaks: np.ndarray         # R-peak sample indices into ecg (manually corrected)
    activity: np.ndarray       # (A,) 4 Hz, IDs 0..8
    label_hr: np.ndarray       # ECG HR, bpm, one per 8 s window / 2 s step
    extra: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return len(self.bvp) / FS["bvp"]

    @property
    def rpeak_times(self) -> np.ndarray:
        """R-peak times in seconds (the reference beat times)."""
        return self.rpeaks / FS["ecg"]

    @property
    def label_t(self) -> np.ndarray:
        """Centre time (s) of each label window."""
        return np.arange(len(self.label_hr)) * LABEL_STEP_S + LABEL_WIN_S / 2

    def acc_wrist_64(self) -> np.ndarray:
        """Wrist ACC upsampled 32 -> 64 Hz (polyphase, anti-imaged), trimmed to len(bvp)."""
        a = resample_poly(self.acc_wrist, 2, 1, axis=0)
        n = min(len(a), len(self.bvp))
        return a[:n]

    def activity_at(self, t: np.ndarray) -> np.ndarray:
        """Activity ID at arbitrary times t (s)."""
        i = np.clip((np.asarray(t) * FS["activity"]).astype(int), 0, len(self.activity) - 1)
        return self.activity[i]

    def segments(self, min_len_s: float = 30.0) -> list[tuple[int, float, float]]:
        """Contiguous activity runs as (activity_id, t_start, t_end), transients included."""
        a = self.activity
        edges = np.flatnonzero(np.diff(a)) + 1
        starts = np.r_[0, edges]
        ends = np.r_[edges, len(a)]
        out = []
        for s, e in zip(starts, ends):
            ts, te = s / FS["activity"], e / FS["activity"]
            if te - ts >= min_len_s:
                out.append((int(a[s]), ts, te))
        return out


def load_subject(sid: str | int, root: Path = DATA_ROOT) -> Subject:
    sid = f"S{sid}" if isinstance(sid, int) or not str(sid).startswith("S") else str(sid)
    d = _load_pkl(root / sid / f"{sid}.pkl")
    sig = d["signal"]
    return Subject(
        sid=sid,
        bvp=np.asarray(sig["wrist"]["BVP"], dtype=float).ravel(),
        acc_wrist=np.asarray(sig["wrist"]["ACC"], dtype=float),
        ecg=np.asarray(sig["chest"]["ECG"], dtype=float).ravel(),
        rpeaks=np.asarray(d["rpeaks"]).ravel().astype(np.int64),
        activity=np.asarray(d["activity"]).ravel().astype(int),
        label_hr=np.asarray(d["label"], dtype=float).ravel(),
        extra={"questionnaire": d.get("questionnaire"),
               "eda_wrist": np.asarray(sig["wrist"]["EDA"], dtype=float).ravel()},
    )


if __name__ == "__main__":
    import sys

    s = load_subject(sys.argv[1] if len(sys.argv) > 1 else "S1")
    print(f"{s.sid}: {s.duration_s:.0f} s")
    print(f"  bvp {s.bvp.shape}, acc {s.acc_wrist.shape}, ecg {s.ecg.shape}, "
          f"activity {s.activity.shape}, label {s.label_hr.shape}, rpeaks {s.rpeaks.shape}")
    print(f"  label HR: median {np.median(s.label_hr):.1f} bpm, "
          f"range {s.label_hr.min():.1f}-{s.label_hr.max():.1f}")
    for a, t0, t1 in s.segments():
        m = (s.label_t >= t0) & (s.label_t < t1)
        print(f"  {ACTIVITIES[a]:>12s} {t0:7.0f}-{t1:7.0f} s  ECG HR median {np.median(s.label_hr[m]):5.1f}")
