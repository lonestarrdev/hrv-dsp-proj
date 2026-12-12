"""convert dalia SX.pkl files to .mat so matlab can load them (matlab/loadSubject.m)
usage: python export_mat.py S1 S2 ...   (no args = all 15), writes data/mat/SX.mat"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat

from load import ACTIVITIES, load_subject

OUT = Path(__file__).resolve().parent / "data" / "mat"


def export(sid):
    s = load_subject(sid)
    OUT.mkdir(parents=True, exist_ok=True)
    savemat(OUT / f"{s.sid}.mat", {
        "sid": s.sid,
        "bvp": s.bvp,
        "acc_wrist": s.acc_wrist,
        "ecg": s.ecg.astype(np.float32),
        "rpeak_times": s.rpeak_times,
        "activity": s.activity.astype(np.int8),
        "label_hr": s.label_hr,
        "activity_names": np.array([ACTIVITIES[i] for i in range(9)], dtype=object),
    }, do_compression=True)
    print(f"wrote {OUT / s.sid}.mat")


if __name__ == "__main__":
    for sid in sys.argv[1:] or [f"S{i}" for i in range(1, 16)]:
        export(sid)
