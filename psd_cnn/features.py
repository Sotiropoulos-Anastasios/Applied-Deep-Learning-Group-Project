"""Welch log-PSD features for the AHEPA dataset.

The settings are the same as in 04_Welch_PSD_CNN.ipynb (sections 4-6), so the features
match the team's cache exactly:
  - read the preprocessed EEGLAB .set files with MNE, in microvolts, 19 channels, 128 Hz
  - cut each recording into non-overlapping blocks (120 s by default; full blocks only)
  - Welch PSD of each block: 8 s periodic Hann windows, 50 % overlap -> 29 periodograms
    per 120 s block, averaged in linear power
  - keep 0.5-45 Hz (0.125 Hz resolution -> 357 frequency bins) and take log10

Output: one .npz file with
  X      float32 [n_blocks, 19, 357]   log10 PSD in uV^2/Hz
  id     int     [n_blocks]            AHEPA subject number (1..88)
  label  int     [n_blocks]            0 = AD, 1 = FTD, 2 = Control (team encoding)
  start  int     [n_blocks]            first sample of the block
  freqs  float   [357]                 frequency axis in Hz
  channels str   [19]                  channel order
"""
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import signal

mne.set_log_level("WARNING")

FS = 128.0
WELCH_SECONDS = 8
WELCH_OVERLAP = 0.5
FMIN, FMAX = 0.5, 45.0
POWER_FLOOR = 1e-12
GROUP_TO_LABEL = {"A": 0, "F": 1, "C": 2}          # same as ABC_ENCODING in the notebooks
LABEL_NAMES = ["AD", "FTD", "Control"]


def read_participants(tsv_path):
    """AHEPA participants.tsv -> DataFrame with id (int), group, label, age, mmse."""
    df = pd.read_csv(tsv_path, sep="\t")
    df["id"] = df["participant_id"].str.replace("sub-", "", regex=False).astype(int)
    df["group"] = df["Group"].str.strip()
    df["label"] = df["group"].map(GROUP_TO_LABEL)
    if df["label"].isna().any():
        raise ValueError("Unknown group in participants file")
    return df[["id", "participant_id", "group", "label", "Age", "Gender", "MMSE"]]


def welch_log_psd(block, fs=FS, welch_seconds=WELCH_SECONDS):
    """channel x time block -> channel x frequency log10 PSD (uV^2/Hz), plus frequencies.

    With the default 8 s Welch window this is identical to welch_log_psd() in
    04_Welch_PSD_CNN.ipynb. Shorter blocks (16 s, 8 s) need shorter Welch windows
    (4 s, 2 s) so that several windows are still averaged inside each block;
    the frequency resolution is then 1 / welch_seconds (0.25 Hz, 0.5 Hz).
    """
    nperseg = int(round(welch_seconds * fs))
    hann = signal.get_window("hann", nperseg, fftbins=True)        # periodic Hann
    freq, pxx = signal.welch(block, fs=fs, window=hann, nperseg=nperseg,
                             noverlap=int(nperseg * WELCH_OVERLAP), nfft=nperseg,
                             detrend="constant", scaling="density", average="mean", axis=-1)
    keep = (freq >= FMIN) & (freq <= FMAX)
    return np.log10(np.maximum(pxx[:, keep], POWER_FLOOR)).astype(np.float32), freq[keep]


def load_recording(data_root, subject_id):
    """Return (data in uV [19, n_samples], channel names) for one AHEPA subject."""
    path = Path(data_root) / f"sub-{subject_id:03d}" / f"sub-{subject_id:03d}_task-eyesclosed_eeg.set"
    raw = mne.io.read_raw_eeglab(path, preload=False, verbose="ERROR")
    if not np.isclose(raw.info["sfreq"], FS):
        raise ValueError(f"sub-{subject_id:03d}: expected {FS} Hz, got {raw.info['sfreq']}")
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    names = [raw.ch_names[i] for i in picks]
    x = raw.get_data(picks=picks, units="uV").astype(np.float32)
    raw.close()
    return x, names


# Welch window used for each block length: 7 half-overlapping windows for short blocks
WELCH_FOR_WINDOW = {120: 8, 60: 8, 16: 4, 8: 2}


def build_features(data_root, participants_tsv, out_path, window_seconds=120, stride_seconds=None,
                   welch_seconds=None):
    """Compute the log-PSD of every full block of every recording and save one .npz."""
    welch_seconds = welch_seconds or WELCH_FOR_WINDOW.get(window_seconds, WELCH_SECONDS)
    stride_seconds = stride_seconds or window_seconds
    width, stride = int(window_seconds * FS), int(stride_seconds * FS)
    people = read_participants(participants_tsv)
    X, ids, labels, starts, channels, freqs = [], [], [], [], None, None
    for row in people.itertuples(index=False):
        x, names = load_recording(data_root, row.id)
        if channels is None:
            channels = names
        elif names != channels:
            raise ValueError(f"sub-{row.id:03d}: channel order differs")
        n_blocks = 0
        for start in range(0, x.shape[1] - width + 1, stride):
            psd, freqs = welch_log_psd(x[:, start:start + width], welch_seconds=welch_seconds)
            X.append(psd); ids.append(row.id); labels.append(row.label); starts.append(start)
            n_blocks += 1
        if n_blocks == 0:
            print(f"sub-{row.id:03d}: shorter than one block, skipped")
    X = np.stack(X)
    np.savez_compressed(out_path, X=X, id=np.array(ids), label=np.array(labels),
                        start=np.array(starts), freqs=freqs, channels=np.array(channels),
                        window_seconds=window_seconds, stride_seconds=stride_seconds,
                        welch_seconds=welch_seconds)
    print(f"Saved {X.shape[0]} blocks of shape {X.shape[1:]} from {len(set(ids))} subjects -> {out_path}")
    return out_path
