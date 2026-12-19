<div align="center">

# EEG-Based Classification of Neurodegenerative Diseases

**ECE 1553 Applied Deep Learning, Fall 2026, Group 10**
University of Toronto · Department of Electrical & Computer Engineering

Anastasios Sotiropoulos · Ajaybir Randhawa · Hira Irfan

</div>

---

## Overview

Can a deep learning model look at a resting-state EEG recording and tell whether a person has
Alzheimer's disease (AD), frontotemporal dementia (FTD), or is cognitively normal (CN)?

We compare three ways of presenting the EEG to a model, on two datasets (AHEPA and CAUEEG):

| Track | Representation | Models | Lead |
| :-- | :-- | :-- | :-- |
| 1 | Raw waveforms (8-s windows) | CEEDNet (1D ResNet-18), CBraMod | Ajaybir Randhawa |
| 2 | Power spectral density (Welch) | Logistic regression, attention 1D CNN, 2D CNN | Hira Irfan |
| 3 | Bispectrum | Global-local attention MIL | Anastasios Sotiropoulos |

All tracks use subject-level 5-fold cross-validation, so recordings from one person never appear in
both training and test data. The full method and results are in the project report.

## Main results

Balanced accuracy (BA) and AUROC per subject. The complete tables are in the report.

| Task | Best BA | Best AUROC |
| :-- | :-- | :-- |
| AHEPA: AD vs CN | 0.882 (Bispectrum MIL) | 0.909 (CEEDNet) |
| AHEPA: FTD vs CN | 0.779 (PSD logistic regression) | 0.798 (PSD logistic regression) |
| CAUEEG: dementia vs normal | 0.816 (PSD logistic regression) | 0.903 (PSD logistic regression) |
| Zero-shot CAUEEG → AHEPA, AD vs CN | 0.847 (Bispectrum MIL) | 0.921 (CBraMod, linear probe) |
| Fine-tuned CAUEEG → AHEPA, AD vs CN | 0.886 (CEEDNet) | 0.930 (CEEDNet) |

## Repository structure

| Path | Contents |
| :-- | :-- |
| `01_CEEDNet.ipynb` | Track 1: CEEDNet on raw EEG |
| `02_CBraMod.ipynb`, `02_CBraMod_caueeg.ipynb` | Track 1: CBraMod linear probing and fine-tuning |
| `04_Welch_PSD_CNN.ipynb` | Track 2: Welch PSD feature extraction and caching (the models are in `psd_cnn/`) |
| `04b_PSD_CNN_results.ipynb` | Track 2: **demo notebook**, loads saved results, needs no EEG data |
| `psd_cnn/` | Track 2: code package and its own [README](psd_cnn/README.md) |
| `bispectrum/` | Track 3: bispectrum features, MIL models and analysis notebooks (see the READMEs inside) |
| `results/` | Saved predictions, metrics and figures for each track |
| `splits/` | The shared subject-level 5-fold split |
| `EEG_MNE_Dataset_Loaders_epoch_stats.ipynb` | Dataset loading and epoch statistics |
| `03_EEGPT.ipynb`, `05_CWT_Scalogram_CNN.ipynb` | Exploratory starter notebooks, not used in the report |
| `requirements.txt` | Python packages |

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/Sotiropoulos-Anastasios/Applied-Deep-Learning-Group-Project.git
cd Applied-Deep-Learning-Group-Project
pip install -r requirements.txt
```

Then download the preprocessed datasets (see [Datasets](#datasets)) and note the folder you unpack them into.

## Usage

**Quick demo, no data needed.** Open `04b_PSD_CNN_results.ipynb`. It loads the saved predictions in
`results/psd/` and reproduces the Track 2 tables and figures.

**Track 1, raw EEG.** Open `01_CEEDNet.ipynb` or `02_CBraMod.ipynb`, set the dataset path near the
top of the notebook, and run all cells.

**Track 2, power spectrum.**

```bash
# all AHEPA experiments, about 1 hour on a laptop CPU
python -m psd_cnn.run_experiments --data-root "<path>/Our_Preprocessing_AHEPA_old_2026-08-07_020040"

# figures, results table and explainability numbers
python -m psd_cnn.figures

# second dataset and cross-hospital tests
python -m psd_cnn.caueeg --data-root "<path>/Our_Preprocessing_CAUEEG_old_2026-08-08_162010" --out psd_cache/caueeg_psd_120s.npz
python -m psd_cnn.cross_dataset
```

Details are in [`psd_cnn/README.md`](psd_cnn/README.md).

**Track 3, bispectrum.** The notebooks are in `bispectrum/ahepa_bispectrum_DL2/` (AHEPA) and
`bispectrum/caueeg_aristotle_python/` (CAUEEG). Each folder has its own README with the run order.

### How the bispectrum model works

The power spectrum measures how much power the EEG contains at each frequency. The bispectrum
asks a related question. Do the phases at two frequencies line up consistently with the phase
at their sum? For example, one entry in a bispectrum measures the interaction between 6 Hz,
10 Hz and 16 Hz.

For AHEPA, we use two views of each person's EEG. One residual CNN looks at the whole recording.
A second CNN looks at 32-second blocks, each formed by averaging four consecutive 8-second
complex bispectra before taking the magnitude. Gated attention learns how much weight to give
each block. We combine the two views to make one prediction per person. This approach is
called multiple-instance learning (MIL).

### Explore the bispectrum experiments

**See the AHEPA results without EEG data.** Each row below links to an independent notebook
and its saved results. The scores combine held-out predictions across the five outer folds.
The three-class AUROC is the macro average of the three one-vs-rest scores.

| AHEPA notebook | Subjects | BA | AUROC | Saved results |
| :-- | --: | --: | --: | :-- |
| [AD vs CN](bispectrum/ahepa_bispectrum_DL2/notebooks/AHEPA_AD_vs_CN.ipynb) | 65 | 0.882 | 0.884 | [CSV](bispectrum/ahepa_bispectrum_DL2/results/AHEPA_AD_vs_CN.csv) |
| [FTD vs CN](bispectrum/ahepa_bispectrum_DL2/notebooks/AHEPA_FTD_vs_CN.ipynb) | 52 | 0.714 | 0.780 | [CSV](bispectrum/ahepa_bispectrum_DL2/results/AHEPA_FTD_vs_CN.csv) |
| [AD vs FTD](bispectrum/ahepa_bispectrum_DL2/notebooks/AHEPA_AD_vs_FTD.ipynb) | 59 | 0.644 | 0.647 | [CSV](bispectrum/ahepa_bispectrum_DL2/results/AHEPA_AD_vs_FTD.csv) |
| [AD vs FTD vs CN](bispectrum/ahepa_bispectrum_DL2/notebooks/AHEPA_AD_vs_FTD_vs_CN.ipynb) | 88 | 0.618 | 0.738 | [CSV](bispectrum/ahepa_bispectrum_DL2/results/AHEPA_AD_vs_FTD_vs_CN.csv) |

**Try a notebook without EEG data.** From the repository root, run the following commands.

```bash
cd bispectrum/ahepa_bispectrum_DL2
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open `notebooks/AHEPA_AD_vs_CN.ipynb`, leave `SMOKE_TEST = True` and run all cells.
This short run uses synthetic data to check that the code works. Its scores have no clinical meaning.

**Reproduce an AHEPA experiment.** The notebooks read precomputed complex bispectra in HDF5
files. The preprocessed EEG recordings alone are insufficient. Follow the
[data guide](bispectrum/ahepa_bispectrum_DL2/data/README.md) to place the exports under
`data/` or set `AHEPA_RUN_DIR` to their location before starting Jupyter. Set
`SMOKE_TEST = False`, restart the kernel and run your chosen notebook from the top.
The [AHEPA README](bispectrum/ahepa_bispectrum_DL2/README.md) explains the patient splits,
model selection and how to interpret the figures.

**Compare models.** The [AHEPA experiments](bispectrum/ahepa_bispectrum_DL2/experiments/README.md)
explore what changes when we replace attention with voting or averaging, vary the block duration,
or use Transformers to model electrodes and frequency pairs. These experiments are optional.

**Run the CAUEEG experiments.** Start with the [CAUEEG folder](bispectrum/caueeg_aristotle_python/)
for its dataset-specific setup and notebook order. The zero-shot result above measures how well
a model trained on CAUEEG distinguishes AD from CN at AHEPA without fine-tuning on AHEPA.

**Track 3, executed AHEPA notebooks.** Open any run below to see the original held-out
scores, confusion matrix, learning curves and electrode maps without installing Python or
downloading EEG data. The letters identify independent tasks. BA and AUROC are pooled
across the five outer folds.

| Run | Saved notebook | Subjects | BA | AUROC |
| :-- | :-- | --: | --: | --: |
| 06a | [AD vs CN](bispectrum/ahepa_bispectrum_DL2/executed_notebooks/06a_AHEPA_AD_vs_CN_executed.ipynb) | 65 | 0.882 | 0.884 |
| 06b | [FTD vs CN](bispectrum/ahepa_bispectrum_DL2/executed_notebooks/06b_AHEPA_FTD_vs_CN_executed.ipynb) | 52 | 0.714 | 0.780 |
| 06c | [AD vs FTD](bispectrum/ahepa_bispectrum_DL2/executed_notebooks/06c_AHEPA_AD_vs_FTD_executed.ipynb) | 59 | 0.644 | 0.647 |
| 06d | [AD vs FTD vs CN](bispectrum/ahepa_bispectrum_DL2/executed_notebooks/06d_AHEPA_AD_vs_FTD_vs_CN_executed.ipynb) | 88 | 0.618 | 0.738 |

**Track 3, CAUEEG bispectrum notebooks.** The [CAUEEG guide](bispectrum/caueeg_aristotle_python/README.md)
covers setup and data access. Open a saved run for the original plots and pooled metrics.
These two E8 runs used recording-level folds. The logs could not verify independence by person,
so the subject-level description in the overview does not apply to these archives.

| Run | Clean notebook | Saved output | Accuracy | BA | AUROC |
| :-- | :-- | :-- | --: | --: | --: |
| 07a | [Dementia vs Normal](bispectrum/caueeg_aristotle_python/notebooks/07a_CAUEEG_Dementia_vs_Normal.ipynb) | [View run](bispectrum/caueeg_aristotle_python/executed_notebooks/07a_CAUEEG_Dementia_vs_Normal_executed.ipynb) | 0.7964 | 0.7828 | 0.8621 |
| 07b | [FTD vs Normal](bispectrum/caueeg_aristotle_python/notebooks/07b_CAUEEG_FTD_vs_Normal.ipynb) | No saved output | — | — | — |
| 07c | [Dementia vs FTD](bispectrum/caueeg_aristotle_python/notebooks/07c_CAUEEG_Dementia_vs_FTD.ipynb) | No saved output | — | — | — |
| 07d | [Dementia vs FTD vs Normal](bispectrum/caueeg_aristotle_python/notebooks/07d_CAUEEG_Dementia_vs_FTD_vs_Normal.ipynb) | [View run](bispectrum/caueeg_aristotle_python/executed_notebooks/07d_CAUEEG_Dementia_vs_FTD_vs_Normal_executed.ipynb) | 0.7436 | 0.4978 | 0.6748 |

07a evaluated 727 recordings and 07d evaluated 741. The three-class model identified
0 of 14 FTD recordings. The dashes indicate that the source notebooks had no saved outputs.

## Datasets

The project uses three dataset collections, with raw and preprocessed versions identified for each.

| Dataset | Raw version | Preprocessed version | Dataset paper |
| :-- | :-- | :-- | :-- |
| **AHEPA** | [Raw data](https://aristotleuniversity-my.sharepoint.com/:u:/g/personal/eczss_office365_auth_gr/IQDRbao2DhGmTKK18H6Bocv7AVmec-ak2YMwOFr1yPolNc8?e=Mj8Qwl) | [Preprocessed data](https://aristotleuniversity-my.sharepoint.com/:u:/g/personal/eczss_office365_auth_gr/IQAV1kEUSKuCQ6F6o1dCjalrAXYJ0uh2KMjFmo-0TZYotNU?e=gvfkNG) | [A Dataset of Scalp EEG Recordings of Alzheimer’s Disease, Frontotemporal Dementia and Healthy Subjects from Routine EEG](https://doi.org/10.3390/data8060095) |
| **Korean** | [Raw data](https://aristotleuniversity-my.sharepoint.com/:u:/g/personal/eczss_office365_auth_gr/IQBRv6gPdn1pS5MevT0C2_YfAet6aeptqWieOJG_28BOvaE?e=8yaGlf) | [Preprocessed data](https://aristotleuniversity-my.sharepoint.com/:u:/g/personal/eczss_office365_auth_gr/IQDLDpAe5mCxQrD4Y-gkPqezAd9VHaUysUNTcO2SXqGG30o?e=nAaoJR) | [Deep learning-based EEG analysis to classify normal, mild cognitive impairment, and dementia: Algorithms and dataset](https://doi.org/10.1016/j.neuroimage.2023.120054) † |
| **BrainLat** | [Raw data](https://aristotleuniversity-my.sharepoint.com/:u:/g/personal/eczss_office365_auth_gr/IQBs32QqYOWqSKZZVFAgeOOMAQW4zIfCL_So42lM0DTirLE?e=61IDJV) | [Preprocessed data](https://aristotleuniversity-my.sharepoint.com/:u:/g/personal/eczss_office365_auth_gr/IQAu2WnK35pERaVcxGwLl75gAY8BTTtIIxcGrVS9Q_xmkco?e=nykcoQ) | [The BrainLat project, a multimodal neuroimaging dataset of neurodegeneration from underrepresented backgrounds](https://doi.org/10.1038/s41597-023-02806-8) |

The links above point to externally hosted files. **They are not public, unrestricted downloads**: access requires a password.

## Data access and usage

- Dataset access is subject to the permissions set by the original owners.
- No raw or preprocessed EEG files are stored in this repository.
- Publication of a link does not imply permission to redistribute or reuse the underlying data.
