# 24. Is Shannon better than STFT after retraining?

We retrained the same 2D CNN with STFT and Shannon on the official 35/35 recording split. Both used the same target minutes, five inner folds, three seeds and ten epochs. Copies c05/c06 stayed in one inner learning fold.

| Seed | Shannon minus STFT: learning pooled AP | Shannon minus STFT: learning within-night AP |
|---|---:|---:|
| 42 | +0.0142 | +0.0045 |
| 123 | −0.0008 | +0.0044 |
| 2026 | −0.0035 | −0.0062 |

The [protocol](protocol.md) selects Shannon only if it improves both AP measures at every seed. STFT was selected and refit on all learning recordings. The cutoff (0.30339849) maximized balanced accuracy on the three-seed learning-fold predictions.

| Three-seed ensemble, official test | Pooled AP | Pooled PR-AUC | Pooled AUROC | Within-night AP | Within-night PR-AUC | Within-night AUROC |
|---|---:|---:|---:|---:|---:|---:|
| STFT | 0.92670 | 0.92669 | 0.94956 | 0.70784 | 0.70138 | 0.90665 |
| Shannon | 0.92640 | 0.92639 | 0.95052 | 0.71037 | 0.70266 | 0.89361 |

Both scored 14,941 of 17,126 test targets (87.2%); 36.8% of scored targets were A. Mean pooled AP across the three individual seeds: STFT 0.9230 ± 0.0022 SD; Shannon 0.9248 ± 0.0115 SD.

Pooled metrics use all scored minutes. Within-night averages give equal weight to the 31 recordings with both scored classes. PR-AUC uses trapezoidal integration.

At the frozen STFT cutoff there were 5,070 true positives, 1,675 false positives, 7,763 true negatives and 433 scored false negatives. A further 1,022 A and 1,163 N minutes received no score. Sensitivity was 92.1% **among scored A**, but only 77.7% **of all candidate A** were flagged.

[Record split](record_split.csv) · [Per-seed and ensemble results](summary.csv) · [Per-night results](within_night.csv) · [Model and cutoff lock](model_lock.json) · [External evaluation](../25_locked_boundary_transfer/)
