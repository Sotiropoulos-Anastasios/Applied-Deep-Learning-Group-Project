# AHEPA E1–E8 — faster, hardware-aware notebooks

Run from a fresh kernel. Defaults: real AHEPA HDF5 only (`SMOKE_TEST=False`), fivefold collaborator splits, 3 inner folds, fixed 32-s instances (`BLOCK_SIZES=[4]`), max 40 optimization epochs, patience 8, patient batch 4. Each notebook runs 20 fits. Same architecture, data reader, fold-local scaling, patient loss, selection by validation BCE, threshold, live BA and incremental CSVs. No noise augmentation. E1 and E2 share the same training protocol.

## Local hardware
- Run through section 4 (hardware preflight) before `run_nested()`. Check console for device, RAM, recording lengths, eligible 8/16/32/64-s instance durations and dense input size.
- CUDA: probes the longest whole bag using dummy zero inputs, measures forward/backward, optimizer and FP32 evaluation; tries chunks up to 64 and checkpoint fallback. Keeps a 20% free-VRAM margin. Training AMP uses BF16 if supported, else FP16 with gradient scaling. `USE_AMP=False` forces FP32. `AUTO_HARDWARE=False` uses manual chunk/checkpoint settings. GPU diagnostic is not a guarantee and is not clinical model selection.
- CPU: FP32, chunk 32; optional `psutil` RAM guard and dummy training-step timing for configured size. `CPU_PROBE_ALL_BLOCK_SIZES=True` checks all eligible sizes. CPU memory estimates are screening heuristics, not measured peak memory. Install psutil if absent. For a low-memory system reduce `ENCODER_CHUNK`, enable `USE_CHECKPOINT`, or explicitly configure a longer block before rerunning. No automatic changes to EEG block size.
- `instance_sizes.csv`, `hardware_trials.csv`, and `config.json` store the preflight. Only patient-local block magnitudes cached (128 entries / 256 MiB maximum); scaling remains train-only.
- To restore prior fivefold protocol: `INNER_FOLDS=5`, `BLOCK_SIZES=[1,4]`, `MAX_EPOCHS=60`, `PATIENCE=12`. To use LOSO set `CV_MODE='loso'`. Use matched settings for all methods. To compare pure FP32 training set `USE_AMP=False` in all notebooks.

## Tests
Eight reduced synthetic CPU end-to-end tests and CPU full-bag probes passed. Cache results exactly matched uncached block averages. E1/E2 validation BCE and selected epochs matched. Actual AHEPA HDF5 files, user PC and CUDA hardware were unavailable; GPU path and real-data runtime have not been tested. No clinical performance is claimed.

References: https://docs.pytorch.org/docs/stable/notes/amp_examples.html ; https://docs.pytorch.org/docs/stable/checkpoint.html ; https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.mem_get_info.html
