# 19 · Raw ECG: context × bandpass

A 2×2 comparison of one versus five minutes of ECG, with versus without a 0.5–40 Hz bandpass. Every condition uses the same ECG waveform CNN, target labels, 33,087 complete five-minute target contexts, five grouped folds, seed 42, AdamW and three epochs. The one-minute condition sees only the target minute. The five-minute condition sees two minutes on each side.

The models use ECG samples at 100 Hz with training-fold scaling. The filtered arms apply the bandpass separately to each minute, keeping the filter boundaries the same in both contexts.

## Findings

On 33,087 targets, AP/AUROC were **0.526/0.630** (raw, 1 min), **0.607/0.710** (raw, 5 min), **0.542/0.668** (bandpass, 1 min) and **0.561/0.681** (bandpass, 5 min). The raw 5-minute input gained 0.081 AP over 1 minute (95% interval 0.026–0.134). Both bandpass comparisons had intervals that crossed zero.

[Scores](summary.csv) · [Paired group-bootstrap differences](paired_difference.csv)

Run `python src/raw_ecg_factorial.py` from the project root with CUDA-enabled PyTorch. The four source-only transfer fits use folds 1–4 for training and fold 5 for threshold selection; checkpoints are stored under the local cache.
