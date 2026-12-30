# Experiments

See [evaluation splits](splits.md) for recording assignments.

Run commands from the repository root after [setup](#setup). Retraining can overwrite the saved CSVs.

| Experiment | Saved results | Run |
|---|---|---|
| 01 · LightGBM, four beat-level summaries | [Scores](01_lightgbm_features/metrics.csv) | Baseline, then `python src/experiments.py` |
| 02 · 1D CNN, RR + EDR | [Scores](02_cnn1d_rr_edr/metrics.csv) | Same command |
| 03 · 1D CNN, RR only | [Scores](03_cnn1d_rr/metrics.csv) | `python src/experiments.py` |
| 04 · 2D CNN, RR + EDR STFT | [Scores](04_cnn2d_spectrogram/metrics.csv) | Same command |
| 05 · 2D CNN, RR STFT only | [Scores](05_cnn2d_rr/metrics.csv) | Same command |
| 06 · 1D CNN, centered EDR | [Scores](06_cnn1d_centered_edr/metrics.csv) | `python src/edr_offset.py` |
| 07 · 2D CNN, relative EDR log power | [Scores](07_cnn2d_relative_edr_power/metrics.csv) | `python src/edr_offset.py --spectral`, then `python src/edr_comparison.py` |
| 08 · Literature-guided local RR filter | [Matched scores](08_literature_rr_filter/metrics.csv) | `python src/literature_filter.py`, then `python src/literature_summary.py` |
| 09 · Six RR and gap policies | [Scores and coverage](09_filter_sensitivity/summary.csv) | `python src/filter_sweep.py`, then `python src/filter_sweep_summary.py` |
| 10 · Three vs. five minutes, one-minute stride | [Scores](10_context_length/metrics.csv) | `python src/context_length.py`, then `python src/context_length_summary.py` |
| 11 · ViT on the RR and EDR maps | [Scores](11_vit_rr_relative_edr/metrics.csv) | `python src/spectral_vit.py` |
| 12 · Frozen ECGFounder, linear probe | [Scores](12_ecgfounder_linear_probe/metrics.csv) | See setup below, then `python src/ecgfounder_probe.py` |
| 13 · 3, 10 and 30 epochs | [Scores](13_gpu_training_budget/summary.csv) · [Figure](13_gpu_training_budget/learning_curves.png) | `python src/gpu_training_budget.py`, then `python src/gpu_training_summary.py` |
| 14 · STFT vs. Morlet CWT vs. fusion | [Scores](14_stft_cwt_fusion/summary.csv) · [Example maps](14_stft_cwt_fusion/x01_maps.png) | `python src/time_frequency_comparison.py`, then `python src/time_frequency_summary.py` |
| 15 · Continuous wavelet families | [Scores](15_wavelet_sweep/summary.csv) · [Ranking](15_wavelet_sweep/wavelet_ranking.png) | `python src/wavelet_sweep.py`, then `python src/wavelet_sweep_summary.py` |
| 16 · Thresholds and abstentions | [Metrics](16_operating_points/summary.csv) · [Figure](16_operating_points/threshold_outcomes.png) | `python src/operating_points.py`, then `python src/operating_point_summary.py` |
| 17 · EDR vs. measured chest, abdomen and airflow signals | [Eight-record results](17_edr_validation/README.md) | `python src/edr_validation.py` |
| 18 · Context, RR rejection and raw ECG | [Scores](18_context_and_unfiltered_ecg/summary.csv) | `python src/context_and_unfiltered_ecg.py` |
| 19 · One vs. five minutes, with and without bandpass | [Scores](19_raw_ecg_factorial/summary.csv) | `python src/raw_ecg_factorial.py` |
| 20 · Grouped Transformer tuning | [Scores](20_temporal_transformer/summary.csv) | `python src/temporal_transformer.py` |
| 21 · Frozen-model transfer to Dublin | [Scores](21_dublin_transfer/summary.csv) | Dublin preparation and scoring below |
| 22 · Matched wavelet transfer | [Scores](22_shannon_dublin/summary.csv) | `python src/shannon_dublin.py` |
| 23 · Beat extraction and RR retention | [Audit and matched comparisons](23_beat_annotation_audit/) | `python src/beat_symbol_audit.py`, `python src/official_split_study.py beats`, `python src/beat_audit_figure.py` |
| 24 · STFT and Shannon | [Protocol and results](24_official_split_seeds/) | After 23's beat extraction: `python src/official_split_study.py seeds` |
| 25 · Dublin external evaluation | [Scores and event examples](25_locked_boundary_transfer/) | After 24 and both Dublin and respiration downloads: `python src/locked_boundary_transfer.py`, `python src/event_evidence.py` |
| 26 · Frozen vs. random encoder, with CNN reference | [Participant-budget comparison](26_frozen_patch_probe/) | See the pinned checkpoint, then run `python src/frozen_patch_probe.py` |
| 27 · Context × RR filtering | [Paired factorial results](27_context_rr_factorial/) | After 23's beat extraction: `python src/context_rr_factorial.py`, then `python src/context_rr_summary.py` |

## Setup

Use Python 3.10 in a virtual environment. Install [PyTorch](https://pytorch.org/get-started/locally/) with CUDA for the GPU experiments (the saved runs used 2.7.1 with CUDA 11.8). Install the other dependencies and build the source baseline:

```sh
python -m pip install -r requirements.txt
python src/download.py
python src/train.py
python src/evaluate.py
python -m pytest -q
```

The source data path and seed are in [study.yaml](../configs/study.yaml). The versioned datasets are [Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/) and [Dublin](https://physionet.org/content/ucddb/1.0.0/). Raw recordings and model weights are not included.

## Data and cache steps

Use `python src/audit.py` after experiments 01–05 for [coverage and transition analyses](analysis_coverage_and_errors/) and [paired model comparisons](analysis_model_comparison/). Experiment 15 reuses the matched reference runs from 14. Experiments 09, 16, 18, and 22 use the beat cache from 08; 16 also needs the eligibility table from 09. The [missed-minute examples](analysis_coverage_and_errors/a04_missed_minute_ecg_stft.png) distinguish a false negative from a minute rejected before scoring.

- **17:** `python src/download.py --respiration` fetches the eight respiratory companion recordings. The analysis uses the EDR cache from the baseline.
- **21:** Run experiments 19 and 20 to build the source-trained checkpoints. Both train from scratch by default; `--resume` reuses checkpoints from runs with unchanged inputs and settings. Run `python src/download.py --dublin` to fetch the record index, PSG files, sleep stages and respiratory events (about 0.8 GB). Then run `python src/dublin_transfer.py prepare` and `python src/dublin_transfer.py score`.
- **22:** This experiment reuses the Dublin data prepared in 21 and fits its own matched source models.

## ECGFounder setup (12)

Save the pinned [encoder source](https://raw.githubusercontent.com/PKUDigitalHealth/ECGFounder/04edac7/net1d.py) as `cache/ecgfounder/net1d.py` and the [single-lead weights](https://huggingface.co/PKUDigitalHealth/ECGFounder/blob/d9b1793951b2342f5f7e84f1ac03cd37f8a08724/1_lead_ECGFounder.pth) as `cache/ecgfounder/1_lead_ECGFounder.pth`. SHA-256: `f863a38897fb49a27fec7e44008ea3c7bdbd29c77fa4a02ecbb8c56df4f37603`.
