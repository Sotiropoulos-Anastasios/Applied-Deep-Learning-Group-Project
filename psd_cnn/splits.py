"""Shared subject-level split for the whole team.

Every subject is put in exactly one of 5 folds, with roughly the same share of AD, FTD
and Control in each fold (stratified). Splitting by subject, never by block, is what
prevents leakage: blocks from the same person look alike, so if one person's blocks were
in both training and test, the test score would be inflated.

For fold k:  test = fold k,  validation = fold (k+1) mod 5,  train = the other 3 folds.
Validation is only used for early stopping; the test fold is touched once, at the end.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

N_FOLDS = 5
SPLIT_SEED = 1553


def make_split(participants, dataset="ahepa", n_folds=N_FOLDS, seed=SPLIT_SEED):
    """participants: DataFrame with columns id, participant_id, group."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(participants), -1)
    for k, (_, test_idx) in enumerate(skf.split(participants, participants["group"])):
        fold[test_idx] = k
    out = pd.DataFrame({
        "dataset": dataset,
        "id": participants["id"].values,
        "person_key": dataset + ":" + participants["participant_id"].values,
        "group": participants["group"].values,
        "fold": fold,
    })
    return out.sort_values("id").reset_index(drop=True)


def roles_for_fold(split, k, n_folds=N_FOLDS):
    """Return a Series id -> 'train' / 'val' / 'test' for outer fold k."""
    val_fold = (k + 1) % n_folds
    role = np.where(split["fold"] == k, "test", np.where(split["fold"] == val_fold, "val", "train"))
    return pd.Series(role, index=split["id"].values)


def single_split_csv(split, k, path):
    """Write the format expected by SPLIT_CSV in the team notebooks (dataset,id,person_key,split)."""
    s = split[["dataset", "id", "person_key"]].copy()
    s["split"] = roles_for_fold(split, k).values
    s.to_csv(path, index=False)
    return path
