"""Cross-dataset generalization: AHEPA <-> CAUEEG, dementia vs normal.

Shared binary task (the label sets differ between the datasets):
    AHEPA:  AD (36)        -> 1 (dementia),  Control (29) -> 0;  FTD left out
    CAUEEG: Dementia (291) -> 1,             Normal (436)  -> 0;  MCI and FTD left out

Experiments (all evaluated per SUBJECT: mean of block probabilities):
    within_caueeg : 5-fold stratified subject-level CV inside CAUEEG (reference)
    ahepa_to_caueeg : train on all AHEPA AD+CN, test on all CAUEEG Dementia+Normal
    caueeg_to_ahepa : train on all CAUEEG Dementia+Normal, test on all AHEPA AD+CN
    (within-AHEPA AD vs CN is the existing 5-fold result: attn1d_AD_vs_CN / logreg_AD_vs_CN)

Normalization of the test dataset ('norm'):
    source       : z-score with the training data's mean/std (strict: target untouched)
    per_dataset  : each dataset z-scored with its OWN mean/std over all its blocks. Uses no
                   labels of the target, only its unlabeled feature statistics, a standard
                   minimal domain adaptation for recordings from different hospitals/devices.

Models and settings are fixed in advance (the AHEPA recipe): no tuning on the target dataset.
Age is a known confound (CAUEEG dementia is ~12 years older than normal), so an age-only
logistic model is reported as a reference.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .features import read_participants
from .run_experiments import EPOCHS_FOR_WINDOW, FINAL_CFG
from .train import DEFAULT_CFG, predict, refit, set_seed

SEEDS = (0, 1, 2)


def ahepa_binary(npz):
    keep = np.isin(npz["label"], [0, 2])                      # AD, Control
    y = (npz["label"][keep] == 0).astype(int)                  # AD -> 1
    return npz["X"][keep].astype(np.float32), y, npz["id"][keep]


def caueeg_binary(npz):
    d = npz["disease"]
    keep = np.isin(d, ["Dementia", "Normal"])
    y = (d[keep] == "Dementia").astype(int)
    return npz["X"][keep].astype(np.float32), y, npz["id"][keep]


def zscore(fit_x, *xs):
    mu, sd = fit_x.mean(0, keepdims=True), fit_x.std(0, keepdims=True) + 1e-6
    return [((x - mu) / sd).astype(np.float32) for x in xs]


def subject_table(p_block, y, ids):
    uid = np.unique(ids)
    p = np.array([p_block[ids == u].mean() for u in uid])
    t = np.array([y[ids == u][0] for u in uid])
    return uid, p, t


def binary_metrics(t, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(t, pred, labels=[0, 1]).ravel()
    return dict(n=int(len(t)), accuracy=accuracy_score(t, pred), balanced_accuracy=balanced_accuracy_score(t, pred),
                auc=roc_auc_score(t, p), sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                confusion=[[int(tn), int(fp)], [int(fn), int(tp)]])


def fit_predict(model, xtr, ytr, xte, seed, cfg):
    """Returns the probability of class 1 for every test block."""
    if model == "logreg":
        clf = LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced")
        clf.fit(xtr.reshape(len(xtr), -1), ytr)
        return clf.predict_proba(xte.reshape(len(xte), -1))[:, 1]
    net = refit("attn1d", xtr, ytr, 2, seed, cfg, cfg["fixed_epochs"])
    return predict(net, xte)[:, 1]


def run_transfer(src, tgt, model, norm, cfg):
    xs, ys, ids_s = src
    xt, yt, ids_t = tgt
    if norm == "source":
        xs_n, xt_n = zscore(xs, xs, xt)
    else:
        (xs_n,), (xt_n,) = zscore(xs, xs), zscore(xt, xt)
    seeds = (0,) if model == "logreg" else SEEDS
    probs = [fit_predict(model, xs_n, ys, xt_n, 100 + s, cfg) for s in seeds]
    per_seed = [binary_metrics(*subject_table(p, yt, ids_t)[2:0:-1]) for p in probs]
    uid, p_ens, t = subject_table(np.mean(probs, 0), yt, ids_t)
    return per_seed, binary_metrics(t, p_ens), pd.DataFrame(dict(id=uid, true=t, p_dementia=p_ens))


def run_within_caueeg(data, model, cfg, n_folds=5, seed=1553):
    x, y, ids = data
    uid = np.unique(ids)
    ys = np.array([y[ids == u][0] for u in uid])
    folds = list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(uid, ys))
    seeds = (0,) if model == "logreg" else SEEDS
    allp = []
    for s in seeds:
        p_block = np.zeros(len(y))
        for k, (tr_u, te_u) in enumerate(folds):
            tr, te = np.isin(ids, uid[tr_u]), np.isin(ids, uid[te_u])
            xtr, xte = zscore(x[tr], x[tr], x[te])
            p_block[te] = fit_predict(model, xtr, y[tr], xte, 100 * s + k, cfg)
        allp.append(p_block)
    per_seed = [binary_metrics(*subject_table(p, y, ids)[2:0:-1]) for p in allp]
    uid, p_ens, t = subject_table(np.mean(allp, 0), y, ids)
    return per_seed, binary_metrics(t, p_ens), pd.DataFrame(dict(id=uid, true=t, p_dementia=p_ens))


def age_reference(ahepa_tsv, caueeg_csv):
    a = read_participants(ahepa_tsv)
    a = a[a.label.isin([0, 2])]
    a_age, a_y = a.Age.values.astype(float), (a.label.values == 0).astype(int)
    c = pd.read_csv(caueeg_csv)
    c = c[c.disease.isin(["Dementia", "Normal"])]
    c_age, c_y = c.age.values.astype(float), (c.disease.values == "Dementia").astype(int)
    out = dict(
        ahepa_mean_age={"AD": float(a_age[a_y == 1].mean()), "Control": float(a_age[a_y == 0].mean())},
        caueeg_mean_age={"Dementia": float(c_age[c_y == 1].mean()), "Normal": float(c_age[c_y == 0].mean())},
        age_only_auc_within_ahepa=float(roc_auc_score(a_y, a_age)),
        age_only_auc_within_caueeg=float(roc_auc_score(c_y, c_age)),
    )
    m = LogisticRegression().fit(a_age[:, None], a_y)                 # age model AHEPA -> CAUEEG
    out["age_only_ahepa_to_caueeg"] = binary_metrics(c_y, m.predict_proba(c_age[:, None])[:, 1])
    m = LogisticRegression(class_weight="balanced").fit(c_age[:, None], c_y)
    out["age_only_caueeg_to_ahepa"] = binary_metrics(a_y, m.predict_proba(a_age[:, None])[:, 1])
    return out


def summarize(per_seed, ens):
    keys = ["accuracy", "balanced_accuracy", "auc", "sensitivity", "specificity"]
    return dict(mean={k: float(np.mean([m[k] for m in per_seed])) for k in keys},
                std={k: float(np.std([m[k] for m in per_seed])) for k in keys},
                seed_ensemble={k: (float(v) if k != "confusion" else v) for k, v in ens.items()},
                n_seeds=len(per_seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ahepa", default="psd_cache/ahepa_psd_120s.npz")
    ap.add_argument("--caueeg", default="psd_cache/caueeg_psd_120s.npz")
    ap.add_argument("--out", default="results/psd/cross_dataset")
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--models", nargs="+", default=["logreg", "attn1d"])
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = {**DEFAULT_CFG, **FINAL_CFG, "fixed_epochs": EPOCHS_FOR_WINDOW.get(a.window, 10)}
    A, C = ahepa_binary(dict(np.load(a.ahepa))), caueeg_binary(dict(np.load(a.caueeg)))
    print(f"AHEPA AD+CN: {len(np.unique(A[2]))} subjects, {len(A[1])} blocks; "
          f"CAUEEG Dementia+Normal: {len(np.unique(C[2]))} subjects, {len(C[1])} blocks")
    tag = f"_w{a.window}" if a.window != 120 else ""
    rows, results = [], {}
    for model in a.models:
        exps = {"within_caueeg": lambda: run_within_caueeg(C, model, cfg)}
        for norm in ("source", "per_dataset"):
            exps[f"ahepa_to_caueeg_{norm}"] = (lambda n=norm: run_transfer(A, C, model, n, cfg))
            exps[f"caueeg_to_ahepa_{norm}"] = (lambda n=norm: run_transfer(C, A, model, n, cfg))
        for name, fn in exps.items():
            per_seed, ens, pred = fn()
            s = summarize(per_seed, ens)
            results[f"{model}_{name}"] = s
            pred.to_csv(out / f"{model}_{name}{tag}_predictions.csv", index=False)
            rows.append(dict(window_seconds=a.window, model=model, experiment=name, n_test_subjects=ens["n"],
                             **{k: round(v, 3) for k, v in s["mean"].items()},
                             auc_std=round(s["std"]["auc"], 3)))
            print(rows[-1], flush=True)
    results["age_reference"] = age_reference("ahepa_participants.tsv", "caueeg_participants.csv")
    (out / f"summary{tag}.json").write_text(json.dumps(results, indent=1, default=float))
    pd.DataFrame(rows).to_csv(out / f"cross_dataset_table{tag}.csv", index=False)
    print(json.dumps(results["age_reference"], indent=1, default=float))


if __name__ == "__main__":
    main()
