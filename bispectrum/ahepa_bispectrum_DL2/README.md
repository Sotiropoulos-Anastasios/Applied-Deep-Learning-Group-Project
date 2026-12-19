# AHEPA EEG classification with bispectra and a residual CNN

**Question.** Can a model distinguish Alzheimer's disease (AD), frontotemporal dementia (FTD) and healthy controls (CN) using interactions between EEG frequencies?

**What we found.** In the original patient-level cross-validation, the model classified 57 of 65 people correctly for AD versus CN. The three-class task was harder, with 56 of 88 correct. The model identified only 10 of 23 people with FTD in that task. These are exploratory results from one cohort.

## 1. Choose one notebook

Each notebook contains its own reader, model and training loop. Start with [AD versus CN](notebooks/AHEPA_AD_vs_CN.ipynb). You can run any task independently. To inspect the original results without installing anything, open the linked CSVs.

| Notebook | People | Accuracy | Balanced accuracy | ROC AUC | Saved metrics |
|---|---:|---:|---:|---:|---|
| [AD vs CN](notebooks/AHEPA_AD_vs_CN.ipynb) | 65 | 87.69% | 88.22% | 0.8841 | [CSV](results/AHEPA_AD_vs_CN.csv) |
| [AD vs FTD](notebooks/AHEPA_AD_vs_FTD.ipynb) | 59 | 66.10% | 64.37% | 0.6473 | [CSV](results/AHEPA_AD_vs_FTD.csv) |
| [FTD vs CN](notebooks/AHEPA_FTD_vs_CN.ipynb) | 52 | 73.08% | 71.36% | 0.7796 | [CSV](results/AHEPA_FTD_vs_CN.csv) |
| [AD vs FTD vs CN](notebooks/AHEPA_AD_vs_FTD_vs_CN.ipynb) | 88 | 63.64% | 61.78% | 0.7378 | [CSV](results/AHEPA_AD_vs_FTD_vs_CN.csv) |

These figures come from the saved section 6 outputs of the original notebooks. They pool held-out predictions across folds. Balanced accuracy averages group recalls. The first named group is positive in binary tasks. Three-class AUC is the macro average of one-vs-rest AUCs. Different tasks include different people, so their scores do not rank architectures.

## 2. Run it yourself

From this directory in Windows PowerShell, use Python 3.11 and a fresh environment. The dependency ranges are a starting point. The original training environment was not locked.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

On macOS or Linux use `python3.11 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python -m jupyterlab`. For GPU training, use a compatible [PyTorch build](https://pytorch.org/get-started/locally/). The notebooks select CUDA when available and otherwise use the CPU.

1. Open a notebook under `notebooks/`. Select the environment's Python kernel and use **Restart Kernel and Run All Cells**. The default `SMOKE_TEST = True` creates 12 synthetic subjects, reduces the grid resolution and uses one epoch per fit. Check the synthetic banner and look in `synthetic_results/`. Ignore these scores when reporting research results.
2. For real training, follow the [input guide](data/README.md). Set `SMOKE_TEST = False` in section 2. Restart the kernel and run through section 3 first. Verify the path, subject count and diagnostic groups. If the audit fails, resolve the input mismatch before continuing.
3. Run sections 4–6 for the model, nested training and scores. Sections 7–9 provide inference helpers, held-out explanations and ensemble export. Leave `SAVE_CHECKPOINTS = True` for real runs. Set `RUN_XAI = False` to skip attribution. Keep the final cell for export.

## 3. What lives where

| Directory | Purpose |
|---|---|
| [notebooks](notebooks/) | Four primary global/local fusion experiments. Pick one clinical comparison. |
| [experiments](experiments/README.md) | Ten optional AD vs CN variants for comparing pooling, encoders and block duration. |
| [splits](splits/) | The reader uses `ahepa_subject_5fold.csv`. Five fold-specific CSVs document the team's separate train/validation/test assignments. The main notebooks construct inner folds themselves. |
| [reference](reference/) | E5 split audit, historical synthetic test report for five CNNs and a separate CAUEEG split. None is required for the four primary runs. |
| [data](data/README.md) | Input instructions. Keep exported features local. |
| [results](results/) | Aggregate summaries extracted before clearing outputs. No weights or individual predictions. |
| `mil_results/`, `synthetic_results/` | Local real and synthetic run directories created on demand. Keep training logs, audits and checkpoints out of Git. |

## 4. From an EEG recording to one prediction

1. **Measure frequency interactions.** The bispectrum combines Fourier components at two frequencies with the conjugate component at their sum. The notebooks start with these complex estimates already computed. They read only the admissible frequency pairs and align all 19 channels.
2. **Build two views.** For the local view, average four consecutive eight-second complex estimates before taking magnitude. Opposing phases can cancel. Drop an incomplete final block. The global view uses the stored recording-level estimate or the magnitude of the mean complex estimate across all epochs.
3. **Scale within each training split.** Fit separate log transformations and normalization statistics for local and global inputs. Give each person equal influence on the scaling estimates even when recording lengths differ. Reuse the fitted transformations on validation and test subjects.
4. **Combine evidence.** Two masked residual CNNs encode the views. Gated attention learns how much each 32-second block contributes. Concatenating two 32-dimensional embeddings gives the classifier 64 features per person.
5. **Select and test.** Each outer fold holds out a different group of people. The remaining people form five inner folds. Compare kernels 3 and 5 at upper frequencies 15 and 25 Hz using mean validation loss. Select one configuration and average its five inner models' scores for the untouched outer fold. The default full search costs 5 × 4 × 5 = 100 fits per task. The same person's windows stay together.

## 5. Read and reproduce a run

Look in the timestamped output directory for `data_audit.csv`, `training_history.csv`, `fold_metrics.csv`, the Excel workbook, plots and fold ensembles. Close Excel if the workbook is locked. For an interrupted primary run, set `RESUME_RUN_DIR` to that trusted run's directory with the same data and settings. Use `None` for a new run. Only load checkpoints from a trusted source.

Record the Git commit, export version, split file, device and package versions with each result. Scores may vary across environments. Repeated experiments on this cohort can influence research choices. Independent validation is needed before drawing clinical conclusions. Attention and attribution maps describe model behaviour and cannot establish causation.

## Sources

- [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504) and [dataset publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC10388213/)
- [Attention-based deep multiple instance learning](https://proceedings.mlr.press/v80/ilse18a.html)
- [Deep residual learning](https://arxiv.org/abs/1512.03385)
