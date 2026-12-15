# CAUEEG MIL — Aristotle (eczss)

This standalone add-on contains the two uploaded AHEPA notebooks adapted to CAUEEG. It does not replace the earlier global CNN or analysis notebooks. Extract the directory `caueeg_aristotle_mil` under `/home/e/eczss/EEG_CODES/bispectrum/`. The existing `~/.venvs/caueeg` environment and `caueeg` Jupyter kernel are reused. Only run `bash setup_environment.sh` if the environment is not already installed.

## Before training

```bash
cd /home/e/eczss/EEG_CODES/bispectrum/caueeg_aristotle_mil
module load gcc/13.2.0-i python/3.11
source "$HOME/.venvs/caueeg/bin/activate"
python check_caueeg_splits.py
```

The original 727-entry collaborator CSV is included unmodified, with its five deterministic rotating companion files. The default join is collaborator serial -> `realID` -> `newID` -> HDF5 patient_id. The loader checks all assignments, diagnostic labels, completeness, dimensions, and the electrode/frequency geometry. The actual cluster metadata has not been accessed here. If the namespace is confirmed to be newID instead, set `CAUEEG_SPLIT_ID_COLUMN=newID` consistently for preflight and training. Do not change it simply to bypass an error. `caueeg_common.py` has the same pinned paths as the previous package and supports the same CAUEEG environment-variable overrides.

The task is Dementia vs Normal; the split contains no FTD. One bag is one recording. A unique serial is not proof of a unique person. Copy a verified `caueeg_person_map.csv` (MATLAB `id,person_key`) into this directory or point `CAUEEG_PERSON_MAP` to the original map, if available. The loader rejects verified person overlap across folds. Set `CAUEEG_REQUIRE_VERIFIED_PERSON_MAP=1` to require verification. Without it, results are recording-level and person leakage cannot be excluded; optional nested CV is also recording-level unless identities are verified. No reassignment or deduplication of supplied binary entries. No clinical claims from synthetic tests.

## Notebooks and architecture

- `CAUEEG_ResidualCNN_GatedAttentionMIL_E5.ipynb`: E5 local-only residual CNN and 16D gated attention; 32D embedding; original entropy and frozen uniform-attention inference diagnostics.
- `CAUEEG_ResidualCNN_GlobalLocalFusionMIL_E8.ipynb`: same local encoder plus independent global encoder and concatenation before classification. Not a pure pooling-only ablation (extra encoder/parameters).

Both retain the source: 19 ordered electrodes, unique masked triangle, 0.5–15 Hz axes, 0.25 Hz spacing, three residual blocks (8,16,16), kernel grid 3/5, adaptive pool 4, 32D embedding, dropout .25, AdamW LR 0.001, weight-decay grid .001/.01, 4 recording bags per gradient update, max 60 epochs, patience 8, no augmentation, 0.5 threshold, original training-derived `pos_weight` BCE used consistently in train/validation/test. No new loss function or architecture was introduced. All scaling is fitted only on each training partition. Local instances average four consecutive complex 8s epoch bispectra then take magnitude (32s); incomplete trailing instance blocks are dropped; global uses saved whole-recording complex mean magnitude, or fallback mean of all epochs, including trailing epochs. A recording with fewer than the chosen block size stops the run rather than being excluded.

Default `INNER_MODE='holdout'` preserves the exact collaborator 60/20/20 rotation: 5 outer × 4 grid candidates = 20 fits per notebook, 5 winners tested. `INNER_MODE='kfold'; INNER_FOLDS=5` preserves the original AHEPA ensemble method on the fixed CAUEEG outer test folds: 100 fits per notebook, 5 selected ensembles; inner splits are deterministic and stratified (group-stratified when verified IDs are present). Each inner model chooses its own minimum weighted BCE checkpoint; selected candidate has smallest mean validation BCE by default; no refit. Losing candidates never see outer test data.

No AHEPA selected hyperparameters or hardcoded subject IDs are reused. By default both E5 and E8 independently select from the same grid. For a matched comparison, run E5 first and set E8 `MATCH_E5_RUN = Path('/absolute/path/to/completed/CAUEEG_ResidualCNN_GatedAttentionMIL_E5_...')`. The code checks the CAUEEG E5 grid, settings, complete held-out predictions, source versions and exact split plan before using its validation-selected candidates. Do not change inner mode or grid between matched runs. Matched E8 fits 5 models in holdout mode or 25 inner members in nested mode. Compare with E5 as an exploratory ablation.

## Cache and execution

The first run reads the original complex epochs once per recording and writes unnormalized packed block magnitudes and global magnitudes in `epoch_bispectrum_2026-12-11_09-19-16_caueeg_old/mil_packed_cache/`. Subsequent E5/E8 runs reuse the same files. Cache keys include source path, size, mtime, frequency geometry and electrode order. New block size adds files; different MAX_HZ creates a new cache. Atomic writes prevent incomplete cache files from being reused. The cached arrays are disk-backed while original input loading uses only one recording at a time; fold-normalized bags are materialized per split, not persisted. For 100 epochs and 15 Hz, approximately 3.34 MB per recording for 25 blocks plus 0.13 MB for the global map, about 2.5 GB for 727 recordings; real sizes depend on epoch counts. Check storage quota before the first run. No HDF5 is modified. CPU and GPU preflight flags, per-patient printouts (off by default to avoid very large notebooks) and cache settings are editable.

For interactive viewing select the existing `caueeg (Python 3.11.7)` kernel. For training use GPU Slurm (not the 4-core interactive CPU window):

```bash
sbatch submit_caueeg_mil_gpu.sh E5
# after E5 completes, submit E8 (optional matched path set in notebook first)
sbatch submit_caueeg_mil_gpu.sh E8
squeue -u "$USER"
```

Initial request: ampere, 1 GPU, 4 CPU cores, 24 GB system RAM, 6 h. The requested GPU and time limit must be available to your account. Check `sinfo -p ampere,gpu -o '%P %a %l %D %G'`. For a longer job when allowed, `sbatch --partition=gpu --time=24:00:00 submit_caueeg_mil_gpu.sh E5`. Runtime unmeasured; full MIL grid may exceed either limit. Use a single candidate initially if needed, and never choose candidates by test results. The Slurm job fails if CUDA is unavailable. Logs are written under the submission directory; `tail -f caueeg_mil_JOBID.out`.

`run_notebook.py` writes a timestamped executed notebook in `executed_notebooks/` including output cells, and periodically saves received output. Closing browser does not end a submitted Slurm job. Time limit/OOM may interrupt it; the run is not automatically resumed. The original editable notebook remains untouched. Actual result folders: `/home/e/eczss/EEG_CODES/bispectrum/caueeg_mil_results/`. Each contains the native MIL `Experiment_Results.xlsx`, CSVs with grid, per-member metrics and held-out predictions, fold-local scalers/checkpoints, attention and PNG plots. No global-CNN registry format is forced onto MIL. The E5 extra diagnostics write their own CSV/plots after main evaluation.

Synthetic functional checks: set `CAUEEG_MIL_SMOKE=1` or edit `SMOKE_TEST`; outputs go to `synthetic_results` only. Both notebooks were run on synthetic CPU data; the actual cluster GPU, demographics and EEG files are not available for validation here.
