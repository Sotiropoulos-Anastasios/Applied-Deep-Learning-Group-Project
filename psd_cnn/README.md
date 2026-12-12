# Part 2 — Power spectrum + CNN

**Question:** can the power spectrum of a resting-state EEG tell apart people with Alzheimer's
disease (AD), frontotemporal dementia (FTD) and healthy controls (CN)?

**Short answer:** yes, to a useful degree. Using only the spectrum, we classify 61–66 % of people
correctly into three groups (chance is 41 %) and about 76–82 % for AD vs healthy. A model trained
on a second, larger dataset from another hospital (CAUEEG) does even better on our dataset
(82–83 %), which tells us that the main limit is the amount of training data, not the method.

---

## 1. Run it yourself

```bash
pip install -r requirements.txt

# all AHEPA experiments (features + 5-fold cross-validation), about 1 hour on a laptop CPU
python -m psd_cnn.run_experiments --data-root "<path>/Our_Preprocessing_AHEPA_old_2026-08-07_020040"

# figures, results table and explainability numbers
python -m psd_cnn.figures
```

Prefer to just look? Open **`04b_PSD_CNN_results.ipynb`**: it loads the saved results and needs no
EEG data. The EEG files themselves are never stored in this repository.

Optional experiments: `--window 16` or `--window 8` for shorter epochs (section 5), and
`python -m psd_cnn.caueeg` + `python -m psd_cnn.cross_dataset` for the second dataset (section 6).

---

## 2. The data

We use the team's preprocessed AHEPA recordings: **88 people** (36 AD, 23 FTD, 29 healthy),
eyes closed at rest, 19 electrodes, sampled at 128 Hz. Recordings are 4 to 16 minutes long.

**The shared split.** Every person is placed in exactly one of five folds, with a similar mix of
AD, FTD and healthy people in each fold (`splits/ahepa_subject_5fold.csv`, used by the whole
team). For fold *k*, fold *k* is the test set, the next fold is the validation set and the other
three are for training.

We split **by person, never by epoch**. Two epochs from the same person look very alike, so if
one went into training and another into testing, the model could recognise the person instead
of the disease, and the test score would be far too optimistic. This is the most common mistake
on this dataset.

---

## 3. How it works, step by step

### Step 1 — From EEG to a power spectrum

Each recording is cut into **120-second epochs** (431 in total, about 5 per person). For every
epoch and every electrode we estimate the power spectrum with **Welch's method**: we slide an
8-second window along the epoch (half-overlapping, 29 windows), take the spectrum of each window
and average them. Averaging many short spectra gives a much steadier estimate than one long one.

We keep **0.5–45 Hz** in steps of 0.125 Hz (357 frequencies) and take the logarithm, because EEG
power spans several orders of magnitude. Each epoch becomes a small **19 × 357 table**:
19 electrodes by 357 frequencies.

We checked the numbers three ways: they match MNE's own Welch function, the area under each
spectrum equals the signal's variance (as it should), and they match the team's cached features
exactly.

### Step 2 — Making the inputs comparable

Each of the 19 × 357 values is standardised (mean 0, standard deviation 1) using the **training
people only**, so no information from the validation or test people leaks in.
→ Why this helps training: *Lecture 7, Normalization and Residual Learning*.

### Step 3 — The model

The main model is a small **1D convolutional network** (21.6 k parameters):

1. **The same small CNN looks at each electrode's spectrum.** Three convolution layers slide along
   the frequency axis and learn spectral patterns such as "the alpha peak has moved towards
   theta". Sharing one set of weights across all 19 electrodes keeps the model small, which
   matters with so few people. → *Lecture 5, Convolutional NNs* (convolution, weight sharing,
   pooling).
2. **Frequency position is kept.** Instead of averaging over all frequencies at the end, the
   output is pooled into 11 coarse bands of about 4 Hz. An image CNN is meant to ignore *where*
   a pattern is; here, *where* on the frequency axis is exactly the information we need.
   (Our first version averaged everything and was stuck at about 50 %; this change fixed it.)
3. **An electrode "name tag"** (a learned vector per electrode) tells the model where each
   spectrum was recorded, since the shared CNN alone cannot tell Fp1 from O2.
4. **Attention pooling** combines the 19 electrodes with learned weights that add up to 1, so
   we can see which electrodes the model relied on. → *Lecture 9, Seq2Seq Models and
   Transformer* (attention as a softmax-weighted average).
5. **A linear layer with softmax** gives the probability of AD, FTD and CN.
   → *Lecture 3, Multiclass Classification and Backpropagation*.

For comparison we also train a **small 2D CNN** that treats the 19 × 357 table as an image, and
a **logistic regression** on the same inputs as a simple baseline. → *Lectures 5–6* for the CNNs.

### Step 4 — Training

- **Loss:** cross-entropy, weighted so the three groups count equally (they have 36 / 23 / 29
  people), with label smoothing of 0.1 so the model is less over-confident.
- **Optimiser:** AdamW, learning rate 3e-4, weight decay 5e-2; batches of 32; a little Gaussian
  noise added to the inputs as augmentation. → *Lecture 4, Optimizers and Generalization*.
- **How long to train:** with only about 53 training people per fold, the network memorises the
  training set within about 25 epochs (100 % training accuracy) while validation accuracy stops
  improving around epoch 5–10. Validation sets of ~18 people are too small for reliable early
  stopping fold by fold (the minimum was often a lucky dip at epoch 2–3), so we averaged the
  validation curves over all five folds and picked the minimum: **10 epochs**. The final model
  is then retrained on training + validation people (about 70) for those 10 epochs.
  → *Lecture 4* (overfitting, validation, generalization).
- **Seeds:** every CNN result is repeated with 3 random seeds.

**All choices were made on validation data only.** The test folds were used once, at the end.
The candidates we tried are listed in `results/psd/model_selection.csv` and the validation
curves are in `results/psd/val_curves.csv`.

### Step 5 — From epochs to a diagnosis

A person's prediction is the **average of the probabilities of all their epochs**. We report
accuracy, balanced accuracy (fair when groups have different sizes), macro F1 and the confusion
matrix, always **per person**.

---

## 4. Results on AHEPA

5-fold cross-validation over all 88 people; CNN numbers are mean ± standard deviation over 3 seeds.

| Task | Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|---|
| AD / FTD / CN | Logistic regression | 0.625 | 0.610 | 0.605 |
| AD / FTD / CN | **Attention 1D CNN** | 0.610 ± 0.019 | 0.598 ± 0.022 | 0.594 ± 0.021 |
| AD / FTD / CN | 2D CNN | 0.580 ± 0.037 | 0.576 ± 0.038 | 0.569 ± 0.035 |
| AD vs CN | Logistic regression | 0.769 | 0.772 | 0.768 |
| AD vs CN | Attention 1D CNN | 0.764 ± 0.007 | 0.768 ± 0.007 | 0.764 ± 0.007 |
| FTD vs CN | Logistic regression | 0.788 | 0.779 | 0.782 |
| FTD vs CN | Attention 1D CNN | 0.750 ± 0.016 | 0.743 ± 0.018 | 0.744 ± 0.017 |

Chance level for three groups (always guessing AD) is 36 / 88 = 0.41.

**What this means**

- The spectrum clearly carries diagnostic information.
- With 88 people, the CNN matches the simple linear model but does not beat it. The useful
  signal is mostly a shift of power between frequency bands, which a linear model already
  captures, and the CNN overfits quickly.
- FTD is the hardest group and is most often confused with AD.

---

## 5. Does the epoch length matter? (8 s and 16 s)

The raw-EEG models in the team use 8-second epochs, so we repeated everything with shorter epochs.
Shorter epochs need a shorter Welch window, which gives a coarser frequency step.

| Epoch length | Welch window (frequency step) | Epochs per person | Input size |
|---|---|---|---|
| 120 s | 8 s (0.125 Hz) | 4.9 | 19 × 357 |
| 16 s | 4 s (0.25 Hz) | 39.7 | 19 × 179 |
| 8 s | 2 s (0.5 Hz) | 79.9 | 19 × 90 |

Same model, settings and folds. The number of training epochs was again picked from the averaged
validation curves (2 for 16 s, 1 for 8 s: with many more epochs per pass, fewer passes are needed;
`results/psd/val_curves_window.csv`). All three lengths are reported; none was picked by test score.

| Task | Model | 120 s | 16 s | 8 s |
|---|---|---|---|---|
| AD / FTD / CN | Logistic regression | 0.625 | 0.659 | 0.648 |
| AD / FTD / CN | Attention 1D CNN | 0.610 | 0.583 | 0.610 |
| AD vs CN | Logistic regression | 0.769 | 0.800 | 0.815 |
| AD vs CN | Attention 1D CNN | 0.764 | 0.754 | 0.759 |

Shorter epochs help the linear model by 2–5 points, because each person's prediction is averaged
over many more epochs. The CNN does not gain: the extra epochs are noisier and do not fix its
overfitting. In short, the spectrum works just as well with 8-second epochs, so this part is
compatible with the rest of the team.

---

## 6. Does it work on another hospital's data? (AHEPA ↔ CAUEEG)

CAUEEG is a much larger dataset from a hospital in Korea (1,136 recordings). The team's
preprocessed version uses the same 19 electrodes in the same order, 128 Hz and average reference,
so the two datasets can be compared directly. CAUEEG shows the same slowing as AHEPA: the median
theta/alpha power ratio rises from 0.46 (normal) to 0.58 (mild cognitive impairment) to 1.01
(dementia).

**A shared question.** The two datasets use different groups, so we compare on what they have in
common: **dementia vs healthy**. AHEPA: AD (36) vs CN (29), FTD left out. CAUEEG: dementia (291)
vs normal (436), mild cognitive impairment and the 14 FTD cases left out. Everything is set in
advance from AHEPA: nothing is tuned on the dataset being tested.

| Trained on → tested on | Model | Accuracy | Balanced accuracy | AUC |
|---|---|---|---|---|
| AHEPA → AHEPA (5-fold, reference) | Logistic regression | 0.769 | 0.772 | – |
| AHEPA → AHEPA (5-fold, reference) | Attention 1D CNN | 0.764 | 0.768 | – |
| CAUEEG → CAUEEG (5-fold, 727 people) | Logistic regression | 0.825 | 0.816 | 0.903 |
| CAUEEG → CAUEEG (5-fold, 727 people) | Attention 1D CNN | 0.793 | 0.788 | 0.875 |
| **AHEPA → CAUEEG** (train 65, test 727) | Logistic regression | 0.715 | 0.719 | 0.793 |
| **AHEPA → CAUEEG** | Attention 1D CNN | 0.679 | 0.690 | 0.778 |
| **CAUEEG → AHEPA** (train 727, test 65) | Logistic regression | **0.831** | **0.844** | **0.913** |
| **CAUEEG → AHEPA** | Attention 1D CNN | **0.815** | **0.815** | **0.900** |

Here the test dataset is standardised with the training dataset's statistics. We also tried
standardising each dataset with its own statistics (no labels needed): the effect was mixed, so
we keep the stricter version. All numbers are in `results/psd/cross_dataset/cross_dataset_table.csv`.

**Is it just age?** In CAUEEG, the dementia group is about 11.5 years older than the normal group
(76.8 vs 65.3), and age alone already separates them well (AUC 0.82). In AHEPA, the AD and
healthy groups are the same age (66.4 vs 67.9), and an age-only model trained on CAUEEG is at
chance on AHEPA (balanced accuracy 0.50). Our spectrum models trained on CAUEEG still reach
0.82–0.84 on AHEPA, so they learned something about the EEG, not just age.

**What this means**

1. **The spectral signature of dementia carries over between hospitals.** A model trained on one
   dataset works on the other without any retraining (AUC 0.78–0.91).
2. **More people beat same-hospital data.** Trained on 727 CAUEEG people, both models do better
   on AHEPA than AHEPA's own cross-validation (CNN 0.815 vs 0.764). This supports our main
   diagnosis: the AHEPA CNN is limited by the small number of people.
3. Going the other way (AHEPA → CAUEEG) is harder: only 65 training people, and CAUEEG is larger
   and more varied.

---

## 7. What did the model learn? (explainability)

- **Figure 1, the data itself (no model):** AD shows the well-known "slowing" of the EEG: more
  theta (4–8 Hz) and less alpha (8–13 Hz). The theta/alpha ratio has a median of 1.62 for AD,
  0.62 for FTD and 0.23 for healthy people (Kruskal–Wallis p = 1.4 × 10⁻⁷). Healthy people show a
  clear alpha peak near 10 Hz.
- **Figure 4, Integrated Gradients:** we asked the trained CNN which frequencies pushed each
  correct decision. AD decisions are driven by **theta and delta** power, spread over the whole
  scalp; healthy decisions by **alpha**; FTD decisions by **beta (15–20 Hz)**. The model learned
  the known physiology, not artefacts. (Integrated Gradients averages the gradient of the output
  along a straight path from an "average person" spectrum to the real spectrum; backpropagation
  gives these gradients → *Lecture 3*.)
- **Figure 3, attention weights:** the weights stay close to uniform (at most 0.0018 away from
  1/19 = 0.053), so attention explains little here. Small trends: healthy people → back of the
  head (where alpha is strongest), FTD → left frontal and temporal. Integrated Gradients is the
  more informative method.

---

## 8. Limitations

- 88 people from one hospital for the main AHEPA results; FTD has only 23 people.
- Settings were chosen on validation folds inside the same cross-validation, which can make the
  results slightly optimistic.
- The cross-dataset comparison covers only dementia vs healthy, and CAUEEG's dementia group is
  not split by type.
- Attention weights alone are not a reliable explanation.

---

## 9. Files

| File | What it does |
|---|---|
| `features.py` | Welch power spectrum for each epoch (same settings as notebook 04) |
| `splits.py` | The shared person-level 5-fold split |
| `models.py` | Attention 1D CNN and 2D CNN |
| `train.py` | Cross-validation, training, per-person evaluation, logistic-regression baseline |
| `explain.py` | Theta/alpha check, attention weights, Integrated Gradients |
| `figures.py` | Figures 1–4 and the results table |
| `run_experiments.py` | Runs all AHEPA experiments (`--window` for 8 s / 16 s epochs) |
| `caueeg.py` | Power-spectrum features for CAUEEG (same settings as AHEPA) |
| `cross_dataset.py` | AHEPA ↔ CAUEEG experiments and the age check |

Results, figures and tables are in `results/psd/`. Lecture notes referenced above are on the
[course schedule page](https://bereyhi-courses.github.io/dl-utoronto/schedule).
