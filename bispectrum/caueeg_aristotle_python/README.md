# CAUEEG EEG classification with bispectrum and attention MIL

**What can we learn from a whole EEG recording and its shorter segments?** We combine two residual CNNs to classify recordings from Chung-Ang University Hospital. One CNN looks at the full recording. The other looks at consecutive 32-second blocks. A gated attention layer learns how much each block contributes to the final prediction.

## 1. Pick a task

The four E8 notebooks are independent. The numbers identify tasks, not steps in a pipeline. **View run** opens an archived notebook with the original figures and aggregate tables. No installation or EEG data is needed to read it.

| Run | Clean notebook | Saved output | Accuracy | BA | AUROC |
| :-- | :-- | :-- | --: | --: | --: |
| 07a | [Dementia vs Normal](notebooks/07a_CAUEEG_Dementia_vs_Normal.ipynb) | [View run](executed_notebooks/07a_CAUEEG_Dementia_vs_Normal_executed.ipynb) | 0.7964 | 0.7828 | 0.8621 |
| 07b | [FTD vs Normal](notebooks/07b_CAUEEG_FTD_vs_Normal.ipynb) | No saved output | — | — | — |
| 07c | [Dementia vs FTD](notebooks/07c_CAUEEG_Dementia_vs_FTD.ipynb) | No saved output | — | — | — |
| 07d | [Dementia vs FTD vs Normal](notebooks/07d_CAUEEG_Dementia_vs_FTD_vs_Normal.ipynb) | [View run](executed_notebooks/07d_CAUEEG_Dementia_vs_FTD_vs_Normal_executed.ipynb) | 0.7436 | 0.4978 | 0.6748 |

### Reading the results

- **07a** correctly classified 208 of 291 Dementia recordings and 371 of 436 Normal recordings. Balanced accuracy (BA) averages the two group recalls. Dementia is the original dataset label and can include multiple subtypes.
- **07d** added 14 frontotemporal dementia (FTD) recordings. It identified **0 of 14** FTD recordings, despite 74.36% overall accuracy. BA gives all three groups equal weight, which explains the lower 49.78% score. AUROC is the macro average of the three one-vs-rest areas.
- **07b and 07c** contained no saved executions. Their expected cohorts are 450 and 305 recordings respectively. We report no scores for them.

These are pooled, held-out predictions for the CAUEEG E8 experiments. They do not measure transfer to AHEPA. Both saved logs explicitly warn that person identity was unverified. Different recordings from the same individual could appear in separate folds. Treat the results as exploratory recording-level estimates. No claim of patient-level independence or clinical readiness follows from these scores.

## 2. Run a software check without data

Open Windows Command Prompt in this directory. Use a separate environment. Python 3.11 or 3.12 is recommended. The requirements specify dependency ranges. The historical cluster lock file describes a separate environment.

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
set "CAUEEG_MIL_SMOKE=1"
.venv\Scripts\python.exe -m jupyterlab
```

Open [07a](notebooks/07a_CAUEEG_Dementia_vs_Normal.ipynb) and select **Restart Kernel and Run All Cells**. The four clean notebooks default to synthetic mode. Look for the synthetic banner and 12 simulated recordings. Results appear under `synthetic_results/`. Synthetic metrics have no clinical meaning. Use a fresh kernel for each task.

To run from a terminal without a browser, use the following command in the same environment. The runner keeps a separate local copy of executed cells, including partial work if interrupted. Review local output for identifiers before sharing.

```bat
.venv\Scripts\python.exe run_notebook.py notebooks\07a_CAUEEG_Dementia_vs_Normal.ipynb --kernel python3
```

## 3. Reproduce a real run

Follow the [input guide](data/README.md). You need the project-specific HDF5 features, the private recording crosswalk and six collaborator split files. Use the default locations under `data/` or set the environment variables in the guide. All FTD tasks check the original binary cohort first.

Close any earlier Jupyter server and start a new one after changing the environment. In CMD, from this module, run the following with the same environment as above.

```bat
set "CAUEEG_MIL_SMOKE=0"
.venv\Scripts\python.exe check_caueeg_splits.py && .venv\Scripts\python.exe -m jupyterlab
```

Check the real-data banner and the section 3 cohort audit before continuing. Sections 4–6 define and train the model, then summarize held-out performance. Sections 7–9 cover inference, Integrated Gradients, electrode occlusion and export. Only resume trusted runs with matching data and settings. Keep local logs, patient predictions, maps and model checkpoints private.

## 4. How the main experiments work

1. **Prepare the inputs.** The loader checks 19 channels and the packed frequency triangle. It averages four eight-second complex estimates before taking magnitude. Incomplete trailing blocks are dropped. The main grid uses frequencies up to 15 Hz.
2. **Represent each recording.** Separate training-only scalers and masked residual CNNs encode global and local inputs. Attention pools the local embeddings. The two 32-dimensional representations form a 64-dimensional classifier input.
3. **Choose a model.** Keep the five outer folds and create five inner splits within each development set. Compare kernel sizes 3 and 5 using validation loss. The default real-data search schedules 5 × 2 × 5 = 50 fits per task.
4. **Evaluate.** Average the five selected inner models' scores on the held-out outer fold. Pool across folds for the results above. Attribution plots describe model behavior and cannot establish a causal disease mechanism.

## 5. Folder guide

| Path | Contents |
| :-- | :-- |
| [notebooks](notebooks/) | Four clean tasks with a shared, portable setup cell |
| [executed_notebooks](executed_notebooks/) | Archived 07a and 07d results, 12 figures each. Local paths, stream logs and individual attention tables were removed. Use the clean copies for training. |
| [results](results/) | Two aggregate CSV tables extracted from the original pooled output |
| [experiments](experiments/README.md) | Twenty exploratory notebooks covering global maps, electrode analysis, pooling and earlier model variants |
| [data](data/README.md) | Access instructions and format checks. Place private inputs locally. |
| [cluster](cluster/) | Historical Aristotle setup, package lock and Slurm examples for earlier experiments. Review site modules, environment and resources before submitting from this directory. |
| `caueeg_common.py`, `check_caueeg_splits.py` | Shared paths, recording identifiers and split checks |
| `run_notebook.py` | Headless notebook runner with periodic saves |
| `architecture_metadata.py`, `experiment_registry.py`, `make_caueeg_splits.py` | Research utilities for model metadata, experiment tracking and new split designs. New splits do not reproduce the original runs. |
| `caueeg_mil_results/`, `local_runs/`, `synthetic_results/` | Generated local artifacts excluded from Git |

## Sources

[CAUEEG access and documentation](https://github.com/ipis-mjkim/caueeg-dataset) · [Dataset publication](https://doi.org/10.1016/j.neuroimage.2023.120054) · [Attention-based multiple instance learning](https://proceedings.mlr.press/v80/ilse18a.html)
