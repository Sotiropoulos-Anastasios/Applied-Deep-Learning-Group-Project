"""CAUEEG support: Welch log-PSD features with the SAME settings as AHEPA.

The team's preprocessed CAUEEG run (Our_Preprocessing_CAUEEG_old_2026-08-08_162010) uses the
same pipeline as AHEPA: 19 channels in the same order, 128 Hz, average reference. Files are
<root>/sub-NNNN/<realID>_preprocessed.set, where NNNN = newID in demographics_combined.csv
(identical to caueeg_participants.csv in the repo).

Labels in the file: 0 = Normal, 1 = MCI, 2 = Dementia, 3 = FTD (14 people).
This module keeps the original label in `disease` and leaves task selection to the caller.

Usage (run on the computer that holds the data; outputs a small .npz):
    python -m psd_cnn.caueeg --data-root "<.../Our_Preprocessing_CAUEEG_old_...>" \
        --participants caueeg_participants.csv --out psd_cache/caueeg_psd_120s.npz --window 120
"""
import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from .features import FS, WELCH_FOR_WINDOW, WELCH_SECONDS, welch_log_psd

mne.set_log_level("WARNING")
AHEPA_CHANNELS = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
                  'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz']


def read_caueeg_participants(path):
    df = pd.read_csv(path, dtype={"realID": str})
    df["disease"] = df["disease"].str.strip()
    return df


def recording_path(root, row):
    return Path(root) / f"sub-{int(row.newID):04d}" / f"{row.realID}_preprocessed.set"


def build_caueeg_features(root, participants, out_path, window_seconds=120, welch_seconds=None,
                          start=0, stop=None):
    """Features for participants[start:stop] (chunks keep each run short; merge with merge_chunks)."""
    welch_seconds = welch_seconds or WELCH_FOR_WINDOW.get(window_seconds, WELCH_SECONDS)
    width = int(window_seconds * FS)
    people = read_caueeg_participants(participants).iloc[start:stop]
    X, ids, disease, starts, missing, short = [], [], [], [], [], []
    freqs = None
    for i, row in enumerate(people.itertuples(index=False)):
        path = recording_path(root, row)
        if not path.exists():
            missing.append(int(row.newID)); continue
        raw = mne.io.read_raw_eeglab(path, preload=False, verbose="ERROR")
        if not np.isclose(raw.info["sfreq"], FS):
            raise ValueError(f"{path}: {raw.info['sfreq']} Hz")
        picks = [raw.ch_names.index(c) for c in AHEPA_CHANNELS]      # same order as AHEPA
        x = raw.get_data(picks=picks, units="uV").astype(np.float32)
        raw.close()
        n = 0
        for start in range(0, x.shape[1] - width + 1, width):
            psd, freqs = welch_log_psd(x[:, start:start + width], welch_seconds=welch_seconds)
            X.append(psd); ids.append(int(row.newID)); disease.append(row.disease); starts.append(start)
            n += 1
        if n == 0:
            short.append(int(row.newID))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(people)} recordings", flush=True)
    np.savez_compressed(out_path, X=np.stack(X), id=np.array(ids), disease=np.array(disease),
                        start=np.array(starts), freqs=freqs, channels=np.array(AHEPA_CHANNELS),
                        window_seconds=window_seconds, welch_seconds=welch_seconds)
    print(f"Saved {len(X)} blocks from {len(set(ids))} subjects -> {out_path}; "
          f"missing files: {len(missing)}, too short: {len(short)}")


def merge_chunks(chunk_paths, out_path):
    parts = [dict(np.load(p)) for p in sorted(chunk_paths)]
    merged = {k: np.concatenate([d[k] for d in parts]) for k in ["X", "id", "disease", "start"]}
    for k in ["freqs", "channels", "window_seconds", "welch_seconds"]:
        merged[k] = parts[0][k]
    np.savez_compressed(out_path, **merged)
    print(f"Merged {len(parts)} chunks: {len(merged['id'])} blocks, {len(np.unique(merged['id']))} subjects -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--participants", default="caueeg_participants.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--merge", nargs="*", help="chunk .npz files to merge into --out (no feature computation)")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.merge:
        merge_chunks(a.merge, a.out)
    else:
        build_caueeg_features(a.data_root, a.participants, a.out, a.window, start=a.start, stop=a.stop)


if __name__ == "__main__":
    main()
