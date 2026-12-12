"""Run every PSD experiment and save tables + figures.

Usage (from the repo root):
    python -m psd_cnn.run_experiments --data-root "<path to Our_Preprocessing_AHEPA_old_...>"

Steps: (1) build the features if they are not cached, (2) 5-fold subject-level CV for the
logistic-regression baseline, the attention 1D CNN and the 2D CNN, 3 seeds each,
(3) binary tasks, (4) explainability figures. Outputs go to results/psd/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .features import build_features
from .train import run_cv

# Final settings, chosen on the VALIDATION folds only (see results/psd/model_selection.csv).
# Chosen on VALIDATION data only:
#  - architecture: frequency-position encoder (lowest validation loss among candidates A-H,
#    results/psd/model_selection.csv)
#  - schedule: lr 3e-4, weight decay 5e-2, label smoothing 0.1, and 10 epochs = minimum of the
#    validation loss averaged over the 5 folds (results/psd/val_curves.csv)
#  - final models are trained on train + validation folds (4/5 of subjects) for 10 epochs.
FINAL_CFG = dict(relative=False, lr=3e-4, weight_decay=5e-2, label_smoothing=0.1, fixed_epochs=10)
# Window-length experiment: same recipe, epochs = minimum of the pooled validation loss for each
# block length (results/psd/val_curves_window.csv). Shorter blocks give many more blocks per
# epoch, so fewer epochs are needed for a similar number of training steps.
EPOCHS_FOR_WINDOW = {120: 10, 16: 2, 8: 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--participants", default="ahepa_participants.tsv")
    ap.add_argument("--split", default="splits/ahepa_subject_5fold.csv")
    ap.add_argument("--cache", default="psd_cache")
    ap.add_argument("--out", default="results/psd")
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--only", nargs="*", help="subset of experiment names to run")
    a = ap.parse_args()
    ap_threads = int(__import__("os").environ.get("PSD_THREADS", "0"))
    if ap_threads:
        torch.set_num_threads(ap_threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache); cache.mkdir(exist_ok=True)
    feat = cache / f"ahepa_psd_{a.window}s.npz"
    if not feat.exists():
        build_features(a.data_root, a.participants, feat, a.window)
    data = dict(np.load(feat))
    final_cfg = dict(FINAL_CFG, fixed_epochs=EPOCHS_FOR_WINDOW.get(a.window, FINAL_CFG["fixed_epochs"]))
    suffix = "" if a.window == 120 else f"_w{a.window}"
    split = pd.read_csv(a.split)
    experiments = {
        "logreg_3class": ("logreg", "3class", dict(relative=False, C=0.01)),
        "attn1d_3class": ("attn1d", "3class", final_cfg),
        "cnn2d_3class": ("cnn2d", "3class", final_cfg),
        "logreg_AD_vs_CN": ("logreg", "AD_vs_CN", dict(relative=False, C=0.01)),
        "attn1d_AD_vs_CN": ("attn1d", "AD_vs_CN", final_cfg),
        "logreg_FTD_vs_CN": ("logreg", "FTD_vs_CN", dict(relative=False, C=0.01)),
        "attn1d_FTD_vs_CN": ("attn1d", "FTD_vs_CN", final_cfg),
    }
    for name, (model, task, cfg) in experiments.items():
        if a.only and name not in a.only:
            continue
        print(f"=== {name}")
        seeds = (0,) if model == "logreg" else tuple(a.seeds)
        summary, pred, models = run_cv(data, split, model, task, seeds=seeds, cfg=dict(cfg))
        summary["window_seconds"] = a.window
        name = name + suffix
        (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=1))
        pred.to_csv(out / f"{name}_predictions.csv", index=False)
        if model == "attn1d" and task == "3class" and not suffix:
            torch.save({f"{s}_{k}": (m.state_dict(), st) for (s, k), (m, st) in models.items()},
                       out / f"{name}_models.pt")
        print(name, summary["mean_over_seeds"], "ensemble acc", round(summary["seed_ensemble"]["accuracy"], 3))


if __name__ == "__main__":
    main()
