# Prepare AHEPA inputs

The [OpenNeuro dataset](https://openneuro.org/datasets/ds004504/versions/1.0.6) provides resting-state EEG recordings and participant metadata. Use its Download option for the original recordings. The linked version is a public reference. The exact snapshot used to produce the team's features is unconfirmed.

**To reproduce these runs**, ask the ADL project team for the non-standardized AHEPA export named `epoch_bispectrum_2026-12-10_22-29-58_ahepa_old`, or their matching preprocessing and epoch bispectrum scripts with settings and subject mapping. This module includes neither the converter nor the features. Raw EEG, PSD tables and renamed EEG files cannot substitute for those estimates.

## Placement

Copy the entire export folder into this directory. An example relative to the module root is `data/epoch_bispectrum_2026-12-10_22-29-58_ahepa_old/bispectrum_1.h5`. Subdirectories work. Keep one file per selected ID and avoid duplicate exports. For all four tasks use all 88 subjects (36 AD, 23 FTD, 29 CN).

If the export already lives elsewhere, set this in PowerShell **before launching Jupyter**. Check the example path exists on your machine.

```powershell
$env:AHEPA_RUN_DIR = "$HOME\Desktop\ADL-Project\bispectrum\epoch_bispectrum_2026-12-10_22-29-58_ahepa_old"
Get-ChildItem -LiteralPath $env:AHEPA_RUN_DIR -Recurse -Filter 'bispectrum_*.h5' | Measure-Object
```

Alternatively set `RUN_FOLDER = Path(r"D:\EEG\my_export")` directly in the configuration cell. Leave `SPLIT_DIR` pointing to the bundled splits. The complete 88-row master is required even for a binary task.

## Reader checks

| HDF5 item | Expected content |
|---|---|
| Filename and attributes | `bispectrum_*.h5`. Integer `patient_id` or a numeric filename suffix, `group` matching A/C/F or AD/CN/FTD, comma-separated `channel_names`. If present, `complete` must equal 1 and `num_epochs` must match the arrays. |
| `frequency_hz` | 179 bins from 0.5 to 45 Hz in 0.25 Hz steps. Cropping happens after the input check. |
| `row_idx`, `col_idx` | Unique packed pairs with f1 ≥ f2 and f1 + f2 ≤ 45 Hz. Same ordering across subjects. Attribute `index_base` defaults to 1. |
| `channel_indices` | 19 unique indices. See the notebook's ELECTRODES and ALIASES for accepted names. |
| `epochs/real`, `epochs/imag` | Matching finite arrays of shape (epochs, 19, pairs). Main runs require at least four eight-second epochs per person. |
| `global/real`, `global/imag` | Optional arrays of shape (19, pairs). With no complete pair, the reader derives a global map from the epochs. |

A matching shape cannot validate the original signal processing. Confirm the epoch duration, scaling, channel mapping and preprocessing with the export producer. Never change subject IDs or drop patients to bypass an audit.
