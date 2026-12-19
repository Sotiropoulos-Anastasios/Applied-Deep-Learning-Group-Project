# Local inputs for CAUEEG

Request original EEG access through the [CAUEEG team](https://github.com/ipis-mjkim/caueeg-dataset#dataset-access). Ask the project team for the matching non-standardized eight-second complex bispectrum exports, the recording crosswalk and the exact five-fold files. Raw EEG alone cannot be loaded by these notebooks. The upstream export pipeline is outside this module.

Use the following layout beneath this directory or set the variables before starting Jupyter. Keep all private files outside version control.

| Local path under data/ | Override | Purpose |
|---|---|---|
| epoch_bispectrum_2026-12-11_09-19-16_caueeg_old/ | CAUEEG_RUN_FOLDER | Directory containing bispectrum_*.h5 files. The loader searches recursively and writes mil_packed_cache here. |
| demographics_combined.csv | CAUEEG_DEMOGRAPHICS | Match the recording serial to realID, then newID and the HDF5 patient_id. The disease column supplies the group. |
| caueeg_splits/ | CAUEEG_SPLIT_DIR | caueeg_subject_5fold.csv plus caueeg_fold0_train_val_test.csv through caueeg_fold4_train_val_test.csv |
| caueeg_person_map.csv | CAUEEG_PERSON_MAP | Optional verified id,person_key mapping. Set CAUEEG_REQUIRE_VERIFIED_PERSON_MAP=1 to require it. |

The binary master has 727 unique recording keys and columns person_key, label, fold. Each companion adds split. The reader verifies the rotations against the master. The split labels and demographics labels use different numeric encodings. Keep the original files. Change CAUEEG_SPLIT_ID_COLUMN from realID only with verified evidence of a different namespace.

07a needs 291 Dementia and 436 Normal recordings. All FTD tasks first validate that entire cohort and then require all 14 FTD exports before filtering to the requested groups. The code extends the folds for FTD using seed 42. MCI is excluded. A recording identifier alone cannot establish that different recordings belong to different people.

Each completed HDF5 file must identify its group and patient_id. Check complete=1, num_epochs, channel_names and channel_indices for 19 channels, frequency_hz (0.5–45 Hz at 0.25 Hz), packed row_idx and col_idx, and epochs/real and epochs/imag shaped as epochs by channels by frequency pairs. Keep at least four epochs per recording. Confirm source preprocessing and duration separately. Check disk space and write permissions before creating caches.

Run python check_caueeg_splits.py for the binary cohort. For FTD, also inspect the extended cohort audit in section 3 before training. If validation fails, resolve the data mismatch. Generating a different split changes the experiment.
