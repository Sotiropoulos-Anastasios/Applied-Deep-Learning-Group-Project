# Initial exploration

These 20 notebooks retain the exploratory code with output cells cleared. They are independent of the main 07 series. Some use earlier feature formats, cluster settings or a prior E5 reference run. Read the configuration before executing. The main notebooks' synthetic default does not apply to these experiments.

| Filename pattern | Question |
|---|---|
| patient, electrode, advanced | How do individual and group bispectra vary across electrodes? |
| global_bispectrum_cnn_grid_v4 | How well does a CNN classify whole-record maps? |
| MajorityVoting, MeanMIL, StatisticalMIL | What changes if local predictions vote or embeddings are summarized directly? |
| GatedAttentionMIL | Can learned weights pool local blocks? |
| GlobalLocalFusionMIL | What does a separate whole-record encoder add? |

Matched variants depend on reference settings. Checkpointed variants add recovery code. Use a trusted checkpoint from the corresponding configuration. For the reported scores, use the [main run table](../README.md).
