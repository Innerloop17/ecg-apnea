# 26. Do frozen time-series transformer features reduce the need for labeled participants?

The three models use the same 29,450 RR/EDR windows and five grouped folds. Each fold uses nested training sets of 4, 8, 16 and all available groups (22–26).

- **Pretrained PatchTST:** resample each train or test window from 1,200 to 512 points with a polyphase filter. Concatenate the two channel summary tokens (256 features). Disable masking and dropout; fit only scaling and L2 logistic regression (C=1).
- **Random PatchTST:** same frozen encoder architecture and classifier, initialized from seed 42.
- **CNN:** STFT with relative EDR power at 4 Hz; train the compact 2D CNN for ten epochs.

## Results

| Training groups per fold (subset seed 42) | Pretrained PatchTST AP / AUROC | Random PatchTST AP / AUROC | STFT CNN AP / AUROC |
|---|---:|---:|---:|
| 4 | 0.603 / 0.720 | 0.544 / 0.647 | 0.468 / 0.627 |
| 8 | 0.732 / 0.819 | 0.596 / 0.742 | 0.857 / 0.890 |
| 16 | 0.750 / 0.831 | 0.586 / 0.726 | 0.900 / 0.924 |
| All (22–26) | 0.769 / 0.844 | 0.626 / 0.763 | 0.904 / 0.933 |

Pretrained beat random in all six runs at 4 and 8 groups. It beat the CNN on AP in two of three 4-group selections. The CNN led all three 8-group selections.

The [IBM checkpoint card](https://huggingface.co/ibm-research/testing-patchtst_etth1_pretrain/tree/5dcaab0b40fa2b8a3843e2197e1f6b6e53ecd363) leaves the pretraining dataset unspecified.

**Reproduce:** prepare the source beat caches and experiment 07 predictions. With the project's CUDA environment and Transformers 4.55.0, fetch the two files below and run from the project root:

```sh
hf download ibm-research/testing-patchtst_etth1_pretrain config.json model.safetensors --revision 5dcaab0b40fa2b8a3843e2197e1f6b6e53ecd363 --local-dir cache/patchtst_etth1
python src/frozen_patch_probe.py
python src/frozen_patch_probe.py --repeat-subsets
```

Weight file SHA-256: `1ac3d606577625150561539791f3eae87058ea8ccfa67c45cb22205657b81103`.

[Learning curves by group budget](participant_budgets.png) · [Pooled AP and AUROC](summary.csv) · [Groups used at each budget](training_groups.csv) · [Per-minute predictions](predictions.csv.gz) · [Subset sensitivity results](subset_sensitivity/summary.csv)
