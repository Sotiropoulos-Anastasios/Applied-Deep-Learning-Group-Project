# Optional AD versus CN experiments

Run one notebook at a time using the [main setup](../README.md). The matched variants embed the E5 patient assignments and use the E5 validation winner for each outer fold by default. This saves tuning time but conditions comparisons on choices made for gated attention. E8 also adds a second encoder. The eight-second variants retain the patient assignments and run independent grids.

| Notebook | What changes |
|---|---|
| [BispectralPatchTransformer_MIL_Matched_13](BispectralPatchTransformer_MIL_Matched_13.ipynb) | Encode patches of the frequency map as tokens. |
| [ElectrodeTransformer_MIL_Matched_7](ElectrodeTransformer_MIL_Matched_7.ipynb) | Model interactions between electrodes. |
| [GlobalLocalSpatialTransformer_MIL_Matched_8](GlobalLocalSpatialTransformer_MIL_Matched_8.ipynb) | Use spatial attention on global and local views. |
| [ResidualCNN_GatedAttentionMIL_Matched_5](ResidualCNN_GatedAttentionMIL_Matched_5.ipynb) | Learn a gated weight per local block. This is the E5 reference. |
| [ResidualCNN_GlobalLocalFusionMIL_8sec_BATCH8](ResidualCNN_GlobalLocalFusionMIL_8sec_BATCH8.ipynb) | Eight-second local instances and eight patients per update. |
| [ResidualCNN_GlobalLocalFusionMIL_E5Matched_8sec_fixed](ResidualCNN_GlobalLocalFusionMIL_E5Matched_8sec_fixed.ipynb) | Eight-second local instances and four patients per update. The original run raised a pooling assertion. The revised grid uses 4 and 8 instead of 8 and 12. |
| [ResidualCNN_GlobalLocalFusionMIL_Matched_8](ResidualCNN_GlobalLocalFusionMIL_Matched_8.ipynb) | Fuse a full-record encoder with attention over local blocks. |
| [ResidualCNN_MajorityVoting_Matched_1](ResidualCNN_MajorityVoting_Matched_1.ipynb) | Classify individual blocks and vote by patient. |
| [ResidualCNN_MeanMIL_Matched_3](ResidualCNN_MeanMIL_Matched_3.ipynb) | Average block embeddings before classification. |
| [ResidualCNN_StatisticalMIL_Matched_4](ResidualCNN_StatisticalMIL_Matched_4.ipynb) | Combine the mean and standard deviation of block embeddings. |

The [results folder](../results/) includes archived pooled tables for seven matched variants. Statistical MIL has no saved output. The two exploratory duration variants are excluded from the matched summaries. The [historical test report](../reference/Test_Report.json) covers five original CNN variants only.
