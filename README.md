# HRV from wrist PPG

DSP 4810 final project. We're trying to see how well heart rate variability can be pulled out
of wrist PPG while people move around, using the chest ECG as the reference.

Data is [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia) (15 subjects, wrist PPG +
accelerometer, chest ECG, labeled activities).

## Setup

1. Download the dataset (2.9 GB), unzip it, then unzip the `data.zip` inside it.
   Put the `PPG_FieldStudy` folder at `data/raw/PPG_FieldStudy`, or point to it with
   `export DALIA_ROOT=/path/to/PPG_FieldStudy`.
2. `pip install -r requirements.txt` (or just use Anaconda)
3. `python load.py S1` should print subject 1's activities with heart rates.

## What's here

- `load.py` - loads a subject and splits it by activity
- `beats.py` - PPG beat detectors (all return beat times in seconds)
- `autocorr_hr.py` - autocorrelation heart rate tracker
- `hr_baseline_eval.py`, `beats_eval.py`, `trough_ma_experiment.py` - checks against the ECG
- `troughBeats.m`, `troughBeats_demo.m` - trough beat detector in MATLAB
- `DSP4810Final.m`, `BVP.csv`, `EDA.csv` - Logan's original exploration (S1 raw wrist data)

Heads up: in DaLiA the wrist and chest clocks drift apart by up to ~1.5 s, so PPG beats can't be
matched to ECG beats with one fixed delay.

## Team

Logan, Akshita, Hari
