# 18 · Temporal context and unfiltered ECG

## Method

All models predict the center-minute A/N label and use the same five grouped folds, seed 42, Adam and three epochs. Scaling is fitted on training data.

- **Context:** train and test the same RR/EDR spectrogram CNN with 1, 3 or 5 minutes on the same 29,450 targets. All three use the original filter and precomputed RR/EDR signals.
- **No RR rejection:** keep every refined-beat interval and its EDR value. Interpolate at 4 Hz across gaps of any length and extend the endpoints. Keep the ECG bandpass and STFT. Fit once on the same 29,450 targets and once on all 33,087 complete five-minute windows.
- **Raw ECG:** a 1D CNN uses the 6,000 samples in the target minute at 100 Hz, with training-fold scaling only.

## Findings

On shared targets, STFT AP/AUROC rose from **0.756/0.840** at 1 minute to **0.881/0.918** at 3 and **0.903/0.932** at 5.

Without RR rejection the matched result was **0.902 AP / 0.931 AUROC**. The all-candidate refit scored all 33,087 eligible minutes (**0.875 AP / 0.913 AUROC**); its AP on the original common targets was 0.897.

The raw one-minute CNN scored all 33,322 complete target minutes (**0.395 AP / 0.470 AUROC**; positive fraction 0.392).

## Outputs

[Results](summary.csv) | [Paired differences](paired_difference.csv) (500 group-bootstrap draws)

## Run

With CUDA, the baseline cache, beat cache from experiment 08 and predictions from experiment 07, run `python src/context_and_unfiltered_ecg.py`.
