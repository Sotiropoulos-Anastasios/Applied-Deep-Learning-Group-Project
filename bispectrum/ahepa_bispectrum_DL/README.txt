AHEPA CNN V4 — consistent objective, optional MLP, validation-only grid search

Copy the notebook and both Python helpers into your existing bispectrum project.
Keep the six collaborator CSVs, original HDF5 files, and existing experiment registry CSVs.
Do not replace or delete your historical results database. Back it up first.
Install dependencies in your notebook kernel (especially xlsxwriter):
  pip install numpy pandas h5py matplotlib scikit-learn ipykernel xlsxwriter
Install PyTorch with CUDA using the official PyTorch installation instructions if needed.

Defaults: AD vs CN, 5 outer folds, original holdout validation, 8 grid candidates,
complex_mean, unique input, 15 Hz, 19 electrodes, weighted BCE, fixed threshold .5.
Set INNER_FOLDS=3 for inner stratified cross-validation; after candidate selection the
winner is trained using the original outer development holdout for checkpoint selection.
Set GRID_SEARCH=False for a single configuration, and CV_MODE='loso' for LOSO.
Class weighting is fixed across candidates and derived only from each training partition.
All three losses use identical weights; unweighted BCE is diagnostic only.
Set RUN_XAI=True for held-out winner explanations. Heterogeneous input geometry or
representation prevents joint XAI aggregation; fold NPZ files are always saved when enabled.

Grid results describe the outer evaluation of a model-selection procedure, not a single model.
Do not choose a configuration by outer test results. Historical AHEPA explorations mean
external independent validation is still needed.

Output: normal run files plus grid_trials.csv, grid_selection.csv, grid_learning_curves.csv,
inner_split_assignments.csv, grid_summary.csv. Registry adds Grid trials and Grid selection
sheets, and records actual winning architecture in Fold details and Architecture.
Only winning candidates are evaluated on test patients. Close Excel while saving.

Tested with synthetic HDF5 files, real collaborator splits, two candidates and two epochs:
1 five-fold holdout split, two LOSO outer splits with two inner folds, mixed input frequency
ranges/representations, MLP and linear heads, XAI for holdout, cache, and registry Excel export.
No real EEG performance results have been generated. CPU-only test environment.
