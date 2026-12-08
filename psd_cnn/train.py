"""Subject-level 5-fold cross-validation for the PSD models and a logistic-regression baseline.

Protocol (the same for every model, so the numbers are comparable):
  1. For outer fold k: test = fold k, validation = fold k+1, train = remaining 3 folds.
  2. Standardize each (channel, frequency) value with the mean / std of the TRAINING
     blocks only (no information from validation or test leaks in).
  3. Train on blocks with class-weighted cross-entropy (classes are unbalanced: 36/23/29).
  4. Early stopping on the validation loss computed per SUBJECT.
  5. Subject prediction = average of the softmax probabilities of that subject's blocks.
  6. Collect the out-of-fold prediction of all 88 subjects and compute the metrics once.
"""
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from .models import MODELS, count_parameters
from .splits import N_FOLDS, roles_for_fold

TASKS = {   # task name -> (labels kept, class names after re-indexing)
    "3class": ([0, 1, 2], ["AD", "FTD", "Control"]),
    "AD_vs_CN": ([0, 2], ["AD", "Control"]),
    "FTD_vs_CN": ([1, 2], ["FTD", "Control"]),
    "AD_vs_FTD": ([0, 1], ["AD", "FTD"]),
}


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_task(data, task):
    keep, names = TASKS[task]
    mask = np.isin(data["label"], keep)
    remap = {old: new for new, old in enumerate(keep)}
    y = np.array([remap[v] for v in data["label"][mask]])
    return data["X"][mask], y, data["id"][mask], names


def standardize(train_x, *others):
    mu, sd = train_x.mean(0, keepdims=True), train_x.std(0, keepdims=True) + 1e-6
    return [(a - mu) / sd for a in (train_x, *others)], (mu, sd)


def subject_probs(block_probs, ids):
    """Average block probabilities per subject -> (unique ids, [n_subjects, n_classes])."""
    uid = np.unique(ids)
    return uid, np.stack([block_probs[ids == u].mean(0) for u in uid])


def subject_labels(y, ids, uid):
    return np.array([y[ids == u][0] for u in uid])


def metrics(y_true, y_pred, n_classes):
    return dict(accuracy=accuracy_score(y_true, y_pred),
                balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
                macro_f1=f1_score(y_true, y_pred, average="macro"),
                confusion=confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist())


@torch.no_grad()
def predict(model, x, batch=256):
    model.eval()
    out = [torch.softmax(model(torch.from_numpy(x[i:i + batch])), 1) for i in range(0, len(x), batch)]
    return torch.cat(out).numpy()


def train_one(model_name, xtr, ytr, xva, yva, idva, n_classes, seed, cfg):
    set_seed(seed)
    model = MODELS[model_name](n_channels=xtr.shape[1], n_classes=n_classes)
    counts = np.bincount(ytr, minlength=n_classes)
    weights = torch.tensor(len(ytr) / (n_classes * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    xtr_t, ytr_t = torch.from_numpy(xtr), torch.from_numpy(ytr).long()
    uid_va, = (np.unique(idva),)
    yva_subj = torch.from_numpy(subject_labels(yva, idva, uid_va)).long()
    best, best_loss, bad, history = None, np.inf, 0, []
    g = torch.Generator().manual_seed(seed)
    for epoch in range(cfg["max_epochs"]):
        model.train()
        perm = torch.randperm(len(xtr_t), generator=g)
        for i in range(0, len(perm), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            xb = xtr_t[idx]
            if cfg["noise_std"] > 0:      # light augmentation in standardized units
                xb = xb + cfg["noise_std"] * torch.randn(xb.shape, generator=g)
            loss = loss_fn(model(xb), ytr_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        # validation loss per subject (what we actually care about)
        _, p = subject_probs(predict(model, xva), idva)
        val_loss = nn.functional.nll_loss(torch.log(torch.from_numpy(p) + 1e-8), yva_subj).item()
        history.append(val_loss)
        # The validation set has only ~18 subjects, so the raw loss is noisy and its
        # minimum is often a lucky dip at epoch 2-3. Use a trailing 5-epoch moving average.
        smooth = float(np.mean(history[-cfg["smooth"]:]))
        if epoch + 1 >= cfg["min_epochs"] and smooth < best_loss - 1e-4:
            best_loss, best, bad = smooth, copy.deepcopy(model.state_dict()), 0
            best_epoch = epoch + 1
        elif epoch + 1 >= cfg["min_epochs"]:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best)
    uid, p = subject_probs(predict(model, xva), idva)
    val_acc = float((p.argmax(1) == subject_labels(yva, idva, uid)).mean())
    return model, dict(epochs_run=epoch + 1, best_epoch=best_epoch,
                       best_val_loss=round(best_loss, 4), val_acc=round(val_acc, 3))


def refit(model_name, x, y, n_classes, seed, cfg, epochs):
    set_seed(seed + 7)
    model = MODELS[model_name](n_channels=x.shape[1], n_classes=n_classes)
    weights = torch.tensor(len(y) / (n_classes * np.bincount(y, minlength=n_classes)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.get("label_smoothing", 0.0))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    xt, yt = torch.from_numpy(x), torch.from_numpy(y).long()
    g = torch.Generator().manual_seed(seed + 7)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(perm), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            xb = xt[idx] + cfg["noise_std"] * torch.randn(xt[idx].shape, generator=g)
            loss = loss_fn(model(xb), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


DEFAULT_CFG = dict(lr=1e-3, weight_decay=1e-2, batch_size=32, max_epochs=150, patience=20, noise_std=0.1,
                   smooth=5, min_epochs=5)


def run_cv(data, split, model_name="attn1d", task="3class", seeds=(0, 1, 2), cfg=None, verbose=True):
    """Return (summary dict, per-subject out-of-fold prediction table, trained models per (seed, fold))."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    X, y, ids, names = select_task(data, task)
    if cfg.get("relative"):
        # Relative spectrum: subtract each block's mean log-power per channel. This removes
        # overall amplitude differences between people/recordings and keeps the SHAPE of
        # the spectrum (e.g. how power is shared between theta and alpha). Done per block,
        # so it uses no information from other subjects.
        X = X - X.mean(axis=2, keepdims=True)
    n_classes = len(names)
    rows, models, fold_info = [], {}, []
    for seed in seeds:
        for k in range(N_FOLDS):
            role = roles_for_fold(split, k)
            r = role.reindex(ids).values
            tr, va, te = r == "train", r == "val", r == "test"
            (xtr, xva, xte), stats = standardize(X[tr], X[va], X[te])
            t0 = time.time()
            trva = tr | va
            if model_name == "logreg":
                # No early stopping needed -> train on train + validation (same data the
                # refitted CNN sees), standardized with train + validation statistics.
                (xfit, xte_), stats = standardize(X[trva], X[te])
                clf = LogisticRegression(C=cfg.get("C", 0.01), max_iter=5000, class_weight="balanced")
                clf.fit(xfit.reshape(len(xfit), -1), y[trva])
                pte = clf.predict_proba(xte_.reshape(len(xte_), -1))
                info, model = {}, clf
            else:
                if cfg.get("fixed_epochs"):
                    # Final protocol: the number of epochs was chosen ONCE from the validation
                    # curves averaged over the 5 folds (results/psd/val_curves.csv); now train
                    # on train + validation for exactly that many epochs.
                    (xfit, xte_), stats = standardize(X[trva], X[te])
                    model = refit(model_name, xfit.astype(np.float32), y[trva], n_classes,
                                  seed * 100 + k, cfg, cfg["fixed_epochs"])
                    pte = predict(model, xte_.astype(np.float32))
                    info = dict(epochs=cfg["fixed_epochs"])
                    models[(seed, k)] = (model, stats)
                    uid, ps = subject_probs(pte, ids[te])
                    for u, p in zip(uid, ps):
                        rows.append(dict(seed=seed, fold=k, id=int(u), true=int(y[ids == u][0]),
                                         pred=int(p.argmax()), **{f"p_{n}": float(v) for n, v in zip(names, p)}))
                    fold_info.append(dict(seed=seed, fold=k, seconds=round(time.time() - t0, 1), **info))
                    if verbose:
                        acc = np.mean([q["pred"] == q["true"] for q in rows if q["seed"] == seed and q["fold"] == k])
                        print(f"  {model_name} {task} seed {seed} fold {k}: subject acc {acc:.2f}")
                    continue
                # Step A: train on train folds, early-stop on validation -> best epoch E.
                model, info = train_one(model_name, xtr.astype(np.float32), y[tr], xva.astype(np.float32),
                                        y[va], ids[va], n_classes, seed * 100 + k, cfg)
                if cfg.get("refit", True):
                    # Step B: retrain a fresh model on train + validation for E epochs.
                    # 4 folds (~70 subjects) instead of 3 (~53): less overfitting/variance.
                    (xfit, xte_), stats = standardize(X[trva], X[te])
                    model = refit(model_name, xfit.astype(np.float32), y[trva], n_classes,
                                  seed * 100 + k, cfg, info["best_epoch"])
                    xte = xte_
                pte = predict(model, xte.astype(np.float32))
            models[(seed, k)] = (model, stats)  # stats = standardization used for the test fold
            uid, ps = subject_probs(pte, ids[te])
            for u, p in zip(uid, ps):
                rows.append(dict(seed=seed, fold=k, id=int(u), true=int(y[ids == u][0]),
                                 pred=int(p.argmax()), **{f"p_{n}": float(v) for n, v in zip(names, p)}))
            fold_info.append(dict(seed=seed, fold=k, seconds=round(time.time() - t0, 1), **info))
            if verbose:
                acc = np.mean([q["pred"] == q["true"] for q in rows if q["seed"] == seed and q["fold"] == k])
                print(f"  {model_name} {task} seed {seed} fold {k}: subject acc {acc:.2f} {info}")
    pred = pd.DataFrame(rows)
    per_seed = {s: metrics(g.true, g.pred, n_classes) for s, g in pred.groupby("seed")}
    # Ensemble over seeds: average probabilities of the same subject from the 3 seeds
    pcols = [f"p_{n}" for n in names]
    ens = pred.groupby("id").agg({**{c: "mean" for c in pcols}, "true": "first"})
    ens_m = metrics(ens.true, ens[pcols].values.argmax(1), n_classes)
    summary = dict(model=model_name, task=task, classes=names, n_subjects=int(pred.id.nunique()),
                   n_parameters=(count_parameters(models[(seeds[0], 0)][0]) if model_name != "logreg" else
                                 int(np.prod(X.shape[1:]) * (n_classes if n_classes > 2 else 1))),
                   cfg=cfg, seeds=list(seeds),
                   mean_over_seeds={m: float(np.mean([v[m] for v in per_seed.values()]))
                                    for m in ["accuracy", "balanced_accuracy", "macro_f1"]},
                   std_over_seeds={m: float(np.std([v[m] for v in per_seed.values()]))
                                   for m in ["accuracy", "balanced_accuracy", "macro_f1"]},
                   seed_ensemble=ens_m,
                   mean_val_loss=(float(np.mean([f["best_val_loss"] for f in fold_info]))
                                  if fold_info and "best_val_loss" in fold_info[0] else None), per_seed={int(s): v for s, v in per_seed.items()}, folds=fold_info)
    return summary, pred, models
