# hrv from wrist ppg

dsp 4810 final project. recovers hrv from wrist ppg on ppg-dalia (15 subjects) and compares it with the chest ecg. cleaning methods: band-pass only, nlms, rls, ssa.

## setup

```
pip install -r requirements.txt   # python 3.11
```

download [ppg-dalia](https://archive.ics.uci.edu/dataset/495/ppg+dalia) and unzip it so the pickles sit at `data/raw/PPG_FieldStudy/S1/S1.pkl` … `S15/S15.pkl`, or point `DALIA_ROOT` at that folder.

## reproduce

```
python run_all.py    # results/results.csv (~45 min)
python lms.py        # results/anc_ceiling.csv, results/nlms_sweep.csv
python figures.py    # figures/*.pdf, results/hrv_*.md
```

`-j N` runs n subjects at once. each needs ~1.5 gb, so keep the default on an 8 gb laptop. everything is deterministic.

## files

- `load.py`: dalia loader
- `autocorr_hr.py`: band-pass, autocorrelation hr
- `beats.py`: beat detectors, interval rejection
- `beats_eval.py`: ppg-to-ecg beat matching, sensitivity and precision
- `lms.py`: nlms and rls, coherence ceiling
- `ssa.py`: accelerometer-guided ssa
- `hrv.py`: hrv metrics
- `run_all.py`: full evaluation
- `figures.py`: figures and tables

the ecg reference is dalia's r-peaks (hamilton detector, then manually corrected), not our own detector.

the matlab scripts (`DSP4810Final*.m`) are exploratory, and no reported number comes from them. run them from the repo root. `data/mat/S1.mat` is committed, and `python export_mat.py S1` rebuilds it.
