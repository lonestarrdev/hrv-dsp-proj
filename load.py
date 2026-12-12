"""ppg-dalia loader, reads SX.pkl and splits each subject by activity
pickles go through a restricted unpickler so they can't run code"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

# folder with S1/ ... S15/, can override with DALIA_ROOT
DATA_ROOT = Path(os.environ.get("DALIA_ROOT", Path(__file__).resolve().parent / "data" / "raw" / "PPG_FieldStudy"))

FS = {"bvp": 64, "acc_wrist": 32, "ecg": 700, "activity": 4}

ACTIVITIES = {0: "transient", 1: "sitting", 2: "stairs", 3: "table_soccer", 4: "cycling",
              5: "driving", 6: "lunch", 7: "walking", 8: "working"}

# only plain numpy arrays allowed in the pickle
ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name} in pickle")


class Subject:
    def __init__(self, sid, d):
        w, c = d["signal"]["wrist"], d["signal"]["chest"]
        self.sid = sid
        self.bvp = np.asarray(w["BVP"], dtype=float).ravel()  # 64 hz
        self.acc_wrist = np.asarray(w["ACC"], dtype=float)    # (n, 3) 32 hz, in g
        self.ecg = np.asarray(c["ECG"], dtype=float).ravel()  # 700 hz
        self.rpeaks = np.asarray(d["rpeaks"]).ravel().astype(np.int64)  # sample idx into ecg, hand corrected
        self.activity = np.asarray(d["activity"]).ravel().astype(int)   # 4 hz, ids 0-8
        self.label_hr = np.asarray(d["label"], dtype=float).ravel()     # ecg hr, 8 s windows, 2 s step
        self.rpeak_times = self.rpeaks / FS["ecg"]
        self.label_t = np.arange(len(self.label_hr)) * 2.0 + 4.0  # window centres
        self.duration_s = len(self.bvp) / FS["bvp"]

    def acc_wrist_64(self):
        """wrist acc upsampled to 64 hz, trimmed to len(bvp)"""
        a = resample_poly(self.acc_wrist, 2, 1, axis=0)
        return a[: min(len(a), len(self.bvp))]

    def activity_at(self, t):
        i = np.clip((np.asarray(t) * FS["activity"]).astype(int), 0, len(self.activity) - 1)
        return self.activity[i]

    def segments(self, min_len_s=30.0):
        """runs of the same activity as (id, t_start, t_end), at least min_len_s long"""
        a = self.activity
        edges = np.flatnonzero(np.diff(a)) + 1
        out = []
        for s, e in zip(np.r_[0, edges], np.r_[edges, len(a)]):
            ts, te = s / FS["activity"], e / FS["activity"]
            if te - ts >= min_len_s:
                out.append((int(a[s]), ts, te))
        return out


def load_subject(sid, root=DATA_ROOT):
    sid = str(sid) if str(sid).startswith("S") else f"S{sid}"
    with open(Path(root) / sid / f"{sid}.pkl", "rb") as f:
        d = SafeUnpickler(f, encoding="latin1").load()
    return Subject(sid, d)


if __name__ == "__main__":
    s = load_subject(sys.argv[1] if len(sys.argv) > 1 else "S1")
    print(f"{s.sid}: {s.duration_s:.0f} s, {len(s.rpeaks)} r-peaks")
    for a, t0, t1 in s.segments():
        m = (s.label_t >= t0) & (s.label_t < t1)
        print(f"  {ACTIVITIES[a]:>12} {t0:7.0f}-{t1:7.0f} s  ecg hr {np.median(s.label_hr[m]):5.1f}")
