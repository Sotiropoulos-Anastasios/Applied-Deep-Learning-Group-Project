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
