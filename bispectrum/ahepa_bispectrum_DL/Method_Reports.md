# AHEPA E1–E8 | Method reports

Each notebook is self-contained. E0 is the supplied global CNN, not a ninth notebook. The default experiment is AD versus CN (positive AD), nested LOSO, and an inner grid over one or four 8-s epochs per block.

### Shared design and experimental controls
- **Data:** the old MATLAB HDF5 export stores `/epochs/real` and `/epochs/imag` in `(epoch, electrode, packed_pair)` order. Align channels by name (including T7/T8/P7/P8 aliases), check the master CSV identity/diagnosis and reconstruct the unique physical triangle. Default frequency crop 0.5–15 Hz, 0.25 Hz resolution, 59 × 59. No interpolation, mirroring or cross-electrode bispectrum is invented.
- **Instance:** for k consecutive saved 8-s epochs, use `abs(mean(complex B))`, not mean magnitude. k=1,4 are the default inner grid; k=2,8 are optional. A partial final block is dropped and recorded; verify epochs are contiguous in the upstream export. Overlapping Fourier subsegments are not independent. This preserves complex cancellation inside blocks but discards explicit phase afterwards. The 32-s block is a hypothesis, not an established optimum.
- **Frequency encoder:** masked 3×3 convolutions 8→16, ReLU, validity-aware 2×2 average pooling after each convolution, then masked adaptive 4×4 average pooling and 256→32 projection. This is adapted from your V4 shallow CNN; the extra embedding and fixed pool size are deliberate modifications, not a reproduction of E0. Retaining coarse frequency location is preferable to collapsing all frequency bins; invalid pixels never enter pooling statistics. No learned frequency-position vectors (grid location is already explicit). No temporal positional encoding: bag pooling is intentionally order invariant.
- **Scaling:** train-only per-electrode `log10(1 + magnitude / ref)`, where ref is the median of patient-specific positive medians, followed by patient-equally-weighted mean/SD. Fit only on inner training or final development IDs; invalid pixels filled with zero after scaling. This equal-patient variant differs from V4 scaling for repeated instances. Magnitude remains amplitude-sensitive; no per-recording amplitude normalization or bicoherence is assumed.
- **Optimization:** AdamW, fixed LR 0.001, weight decay 0.001, dropout 0.25, gradient clipping 5, batches of four patients via gradient accumulation, 60 epochs max and patience 12. Weighted BCE uses `n_negative/n_positive` from training patient counts only. One patient contributes one mean objective, regardless of recording length. No sigmoid inside BCE. Fixed threshold 0.5; weighted scores are not calibrated probabilities. Fixed LR avoids needing outer-validation scheduling when refitting.
- **Validation:** outer LOSO default (65 held-out AD/CN patients), or collaborator master fivefold as an option; 3 stratified patient-level inner folds select block size and epoch budget by mean best validation loss. Reinitialize and train on all outer-development patients for median selected epochs, then test once. No test-based choice or threshold tuning. Every held-out patient contributes one OOF prediction. Report pooled balanced accuracy, accuracy, AUC, AP, F1, MCC, sensitivity/specificity and confusion matrix. Pooled AUC can be affected by score shifts across fitted models. Do not rank/select methods using outer OOF then claim an unbiased final selected model; use independent validation or nest method selection as well.
- **Scope:** no raw EEG artifact correction occurs here; verify upstream ICA/ASR and segmentation before making benchmark-validity claims. The original registry and integrated gradients are not included; outputs are standalone CSV/JSON/checkpoints and, for E5–E8, held-out block attention. Attention weights are not clinical explanations. The default grid requires many training fits, particularly LOSO. Run synthetic mode first and choose fixed fivefold for development if compute is limited. Pin run folder for publication. No clinical results are supplied with this notebook.


## E1 — Epoch CNN + majority voting

**Architecture and embedding:** Each block gets a 32-D CNN embedding and one logit. The head is shared across blocks. At inference the score is the fraction of block logits whose sigmoid is at least 0.5; a tied vote is classified positive.

**Loss:** Patient-balanced mean of block-level weighted BCE. Every block inherits the patient diagnosis; this is weak supervision, not a verified epoch label. Validation uses this same loss; E1 and E2 use identical splits, seeds and selection.

**Analysis:** Hard voting limits the influence of extreme scores but discards confidence and creates tied rankings; the AUC uses vote fractions, not hard patient labels.

## E2 — Epoch CNN + soft voting

**Architecture and embedding:** The same 32-D encoder and linear block head as E1. The patient score is the arithmetic mean of block sigmoid scores, not the sigmoid of a mean logit.

**Loss:** Exactly the same patient-balanced block BCE and validation objective as E1; the only planned difference is inference aggregation.

**Analysis:** Soft voting preserves confidence but can be influenced by poorly calibrated scores; weighted BCE outputs are not calibrated probabilities.

## E3 — Mean multiple-instance learning

**Architecture and embedding:** Encode each block into 32 dimensions; average the embeddings and use a single linear diagnostic head.

**Loss:** One weighted BCE on the patient logit; no inherited block labels. Every patient contributes once.

**Analysis:** Permutation-invariant, low variance and an important control for learned attention. Uniform pooling can dilute sparse informative blocks. With a linear head, mean embeddings are closely related to mean logits, but the training objective differs from voting.

## E4 — Statistical multiple-instance learning

**Architecture and embedding:** Concatenate the mean and population standard deviation of 32-D block embeddings, producing a 64-D patient vector. The SD uses a small numerical stabilizer with zero at zero variance.

**Loss:** Patient-level weighted BCE on a linear head. No auxiliary loss.

**Analysis:** Retains dispersion as a proxy for within-recording variation, unlike mean pooling. SD may reflect artifacts, duration or noise; order and higher moments are discarded. For a single instance, SD is zero.

## E5 — Gated attention MIL

**Architecture and embedding:** 32-D block embeddings feed a 16-D tanh/sigmoid gated attention network; softmax over blocks; weighted sum gives a 32-D patient embedding.

**Loss:** Weighted patient BCE; gradients train both encoder and attention end to end. No entropy or instance-clustering regularizer.

**Analysis:** Learns nonuniform block contributions without epoch labels. Attention is relative within each patient and is not causal attribution. No temporal positional encoding; pooling is permutation-invariant.

## E6 — Electrode graph CNN + gated MIL

**Architecture and embedding:** A shared single-electrode masked CNN gives E × 19 × 32 tokens. Add projected 3-D standard 10–20 coordinates, apply two residual normalized GCN-style layers with symmetric four-nearest-neighbor graph and self-loops, then mean over electrodes. Gated MIL across blocks gives 32-D patient embedding.

**Loss:** One patient weighted BCE; graph weights and encoder learn from diagnosis, adjacency is fixed, not fitted on patients.

**Analysis:** Explicit spatial prior shares information among nearby sensors. The graph is anatomical, not functional or cross-bispectral connectivity. Local mixing may oversmooth; two layers limit depth. Standard montage is not subject-specific anatomy.

## E7 — Electrode Transformer + gated MIL

**Architecture and embedding:** Shared per-electrode CNN yields 19 tokens per block, each 32-D. Add linear projections of centered/scaled 3-D montage coordinates. One pre-norm Transformer layer with 4 heads (8-D per head), 64-D feed-forward layer and mean electrode pooling; gated MIL over blocks.

**Loss:** Single patient BCE. No token labels or temporal prediction objective.

**Analysis:** All electrode pairs can interact, unlike fixed local graph edges. Coordinate encoding identifies location without treating electrode array index as physical distance. Attention is not evidence of physiological connectivity; small cohort motivates a single layer.

## E8 — Global CNN + gated MIL fusion

**Architecture and embedding:** An independent global CNN encodes the saved patient complex mean magnitude into 32 dimensions; a local CNN and gated attention encode blocks into 32 dimensions. Concatenate to 64-D, then dropout and linear diagnosis. Global and local scalers are separately fitted on training patients.

**Loss:** One weighted patient BCE backpropagates through both branches; no extra branch losses.

**Analysis:** Combines long-term phase-consistent coupling with local variability. Branches are correlated and capacity increases, so compare against E0 and E5; branch ablation is a follow-up, not evidence of complementarity by itself.

### References and rationale
- Miltiadous et al. (2026), [AHEPA EEG benchmark](https://doi.org/10.1007/s11571-026-10464-w): subject separation, within-subject structure and complementary metrics.
- Ilse, Tomczak & Welling (2018), [Attention-based Deep Multiple Instance Learning](https://proceedings.mlr.press/v80/ilse18a.html): bag supervision and gated pooling, used directly in E5–E8.
- Kipf & Welling (2017), [Graph Convolutional Networks](https://arxiv.org/abs/1609.02907): symmetric degree normalization; E6 is a residual spatial adaptation, not an exact reproduction.
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762): self-attention and positional information; E7 uses physical coordinates rather than sequence sinusoids.
- Ieracitano et al. (2020), [Multimodal EEG classification in dementia](https://doi.org/10.1016/j.neunet.2019.12.006): precedent for epoch-specific bispectral and wavelet features, not validation of these proposed CNN/MIL models.
- Gómez et al. (2017), [Bispectral analysis of spontaneous EEG in AD](https://doi.org/10.1109/EMBC.2017.8036852): precedent for bispectral dementia characterization.
- MNE [standard montages](https://mne.tools/stable/generated/mne.channels.make_standard_montage.html): standard 10–20 coordinates for E6/E7.
- Supplied V4 CNN and advanced group-analysis notebooks: HDF5 layout, complex averaging, triangular mask and electrode mapping. The new architectures are proposed experiments, not published AHEPA performance claims.


## Running
Set `PROJECT_ROOT`, `RUN_FOLDER`, and `SPLIT_DIR` in section 2. The only required split file is `ahepa_subject_5fold.csv`; real and imaginary per-epoch HDF5 arrays must exist. Install PyTorch for your device and the listed packages. First set `SMOKE_TEST=True`; then reset to False. Synthetic output is separated from real results. Do not use synthetic metrics as model evidence.

## Implementation checks
All eight notebooks passed a CPU end-to-end synthetic test (12 artificial patients; 3 outer grouped folds, 2 inner folds, 1 epoch per fit, 4 Hz crop and 2×2 adaptive pool). Checks included finite outputs, unique held-out patient predictions, attention sums of one, and identical E1/E2 inner selection and loss records. These checks are not clinical validation. The actual HDF5 exports and collaborator CSV were not provided.
