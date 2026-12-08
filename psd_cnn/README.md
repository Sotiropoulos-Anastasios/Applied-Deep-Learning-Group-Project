# Power spectrum (Welch PSD) + CNN — AHEPA

Part 2 of the project: classify AD / FTD / Control from resting-state EEG using the
power spectrum of each electrode, with subject-level cross-validation and explainability.

## Setup

```bash
pip install -r requirements.txt
```

Data: the team's preprocessed AHEPA run `Our_Preprocessing_AHEPA_old_2026-08-07_020040`
(SharePoint link in the main README; 88 subjects, 19 channels, 128 Hz). Data is never committed.

## Run everything

```bash
# 1) features + all cross-validation experiments (about 1 h on a laptop CPU)
python -m psd_cnn.run_experiments --data-root "<path>/Our_Preprocessing_AHEPA_old_2026-08-07_020040"
# 2) figures, results table, explainability numbers
python -m psd_cnn.figures
```

Demo / results walk-through: `04b_PSD_CNN_results.ipynb` (loads the saved results, no training).

## Files

| File | What it does |
|---|---|
| `features.py` | Welch log-PSD per 120 s block (identical to notebook 04; verified: same 431 blocks) |
| `splits.py` | Shared subject-level stratified 5-fold split → `splits/ahepa_subject_5fold.csv` |
| `models.py` | `PSDAttnCNN` (shared 1D CNN per electrode + attention pooling) and `PSD2DCNN` |
| `train.py` | Cross-validation, training, subject-level evaluation, logistic-regression baseline |
| `explain.py` | Theta/alpha check, attention weights, Integrated Gradients |
| `figures.py` | Figures 1–4 and `results/psd/results_table.csv` |

## Shared split (for the whole team)

`splits/ahepa_subject_5fold.csv`: columns `dataset,id,person_key,group,fold`. For fold k:
test = fold k, validation = fold k+1 (mod 5), train = the rest.
`splits/ahepa_fold{k}_train_val_test.csv` are in the `SPLIT_CSV` format of the team notebooks.
Seed 1553, stratified by diagnosis; each fold has 7–8 AD, 5–6 Control, 4–5 FTD.

## Method

1. **Features.** 120 s non-overlapping blocks (431 blocks, ~4.9 per subject). Welch:
   8 s periodic Hann windows, 50 % overlap (29 per block), linear averaging, 0.5–45 Hz,
   0.125 Hz resolution → 19 × 357 log10 PSD (µV²/Hz). Verified against MNE's Welch
   (max difference 2e-7) and Parseval (∫PSD ≈ variance, ratio 1.01).
2. **Normalization.** z-score per (electrode, frequency) using training-subject blocks only.
3. **Model (`PSDAttnCNN`, 21.6 k parameters).** Each electrode's spectrum goes through the
   same small 1D CNN (3 conv layers, pooled to 11 frequency bins of ~4 Hz so the model knows
   WHERE a pattern is) → 32-dim vector, plus a learned electrode embedding → attention
   pooling over the 19 electrodes → linear classifier.
4. **Training.** AdamW (lr 3e-4, weight decay 5e-2), class-weighted cross-entropy with label
   smoothing 0.1, Gaussian input noise 0.1, batch 32, **10 epochs**, trained on train +
   validation folds. 3 seeds.
5. **Evaluation.** Subject prediction = mean of its blocks' probabilities. Out-of-fold
   predictions for all 88 subjects → accuracy, balanced accuracy, macro F1, confusion matrix.

### How the settings were chosen (validation only, test folds never used)

- Architecture candidates A–H → `results/psd/model_selection.csv`. Global-average encoders
  (A–D) could not localize frequency; the frequency-position encoder (G) had the lowest
  mean validation loss.
- Per-fold early stopping was unreliable (~18 validation subjects; minimum often at epoch
  2–3). Validation curves averaged over the 5 folds (`results/psd/val_curves.csv`) showed
  validation accuracy peaks at ~57–60 % by epoch 5–10 and the model then memorizes
  (train accuracy 100 %). The calmer schedule (lower lr, label smoothing) had its pooled
  minimum at epoch 10 → fixed 10 epochs, then refit on train + validation.

## Results (5-fold subject-level CV, 88 subjects; mean ± sd over 3 seeds)

| Task | Model | Accuracy | Balanced acc. | Macro F1 |
|---|---|---|---|---|
| AD / FTD / CN | Logistic regression (baseline) | 0.625 | 0.610 | 0.605 |
| AD / FTD / CN | **Attention 1D CNN** | 0.610 ± 0.019 | 0.598 ± 0.022 | 0.594 ± 0.021 |
| AD / FTD / CN | 2D CNN | 0.580 ± 0.037 | 0.576 ± 0.038 | 0.569 ± 0.035 |
| AD vs CN | Logistic regression | 0.769 | 0.772 | 0.768 |
| AD vs CN | Attention 1D CNN | 0.764 ± 0.007 | 0.768 ± 0.007 | 0.764 ± 0.007 |
| FTD vs CN | Logistic regression | 0.788 | 0.779 | 0.782 |
| FTD vs CN | Attention 1D CNN | 0.750 ± 0.016 | 0.743 ± 0.018 | 0.744 ± 0.017 |

Chance (majority class) for 3 classes = 36/88 = 0.41.

**Takeaways.** (1) Spectra carry clear diagnostic information (61–62 % vs 41 % chance;
~77 % AD vs CN). (2) With 88 subjects the CNN matches but does not beat a regularized
linear model: the information is mostly a linear spectral shift, and the CNN overfits
quickly. (3) FTD is the hardest class; it is mostly confused with AD.

## Explainability

- **Fig. 1 (data only):** AD shows "slowing": theta/alpha ratio median 1.62 (AD),
  0.62 (FTD), 0.23 (CN); Kruskal–Wallis p = 1.4e-7. Controls have a clear ~10 Hz alpha peak.
- **Fig. 4 (Integrated Gradients):** correct AD decisions are driven by theta (4–8 Hz) and
  delta power, spread over the whole scalp; correct Control decisions by alpha (8–13 Hz);
  FTD by beta (15–20 Hz). The model learned the known physiology, not artefacts.
- **Fig. 3 (attention):** attention stays close to uniform (max deviation 0.0018 from
  1/19 = 0.053), so it is a weak explanation here; small trends: Control → occipital
  (alpha generators), FTD → left frontal/temporal. IG is the more informative method.

## Limitations

88 subjects from one hospital; a single dataset; 120 s blocks give few samples per subject;
hyperparameters chosen on validation folds of the same CV (mild optimism); attention weights
are not a faithful explanation by themselves.
