# 22 · Shannon versus STFT on Dublin

We compared Shannon and STFT on the same Dublin nights as experiment 21.

Both use the same 2D CNN and 5-minute RR/EDR windows. Train for 10 epochs with Adam, seed 42 and batches of 64. Apnea-ECG folds 1–4 fit weights and scaling; fold 5 sets the cutoff by balanced accuracy.

Both scored 7,418 of 7,590 complete sleep minutes. A means any event overlap, with ≥10 seconds as the secondary rule. Intervals resample the 25 Dublin nights with fixed scores.

## Results

On the same 7,418 scored Dublin minutes, the Shannon model reached **0.626 AP and 0.766 AUROC**, versus **0.642 AP and 0.781 AUROC** for the matched STFT model. Shannon minus STFT was ?0.016 AP (95% interval: ?0.041 to 0.011) and ?0.015 AUROC (?0.032 to 0.003). The ten-second label rule gives the same ordering. Both models cover 97.7% of the 7,590 candidates. At source-selected thresholds, they alert on 33.1% (Shannon) and 37.2% (STFT) of all positive candidates under the primary rule.

The Dublin paired interval crossed zero. This comparison uses fresh 10-epoch CNN fits.

[Summary](summary.csv) · [Paired differences](paired_difference.csv) · [Training and thresholds](fits.csv) · [Predictions](predictions.csv)

Run `python src/shannon_dublin.py` from the repository root with CUDA-enabled PyTorch, PyWavelets and the source and Dublin caches from the previous experiments.
