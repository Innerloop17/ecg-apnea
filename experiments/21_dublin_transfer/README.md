# 21 · Frozen-model transfer to Dublin

The [25 Dublin studies](https://physionet.org/content/ucddb/1.0.0/) provide modified V2 ECG resampled from 128 to 100 Hz. The EDF header lists the amplitude unit as NV. The four waveform models from 19 and three STFT models from 20 were frozen before scoring.

Candidates need two expert-scored sleep epochs and a complete five-minute ECG window. A means ≥1 second of overlap with an annotated apnea or hypopnea; the secondary rule requires ≥10 seconds. Event times follow the EDF clock, including midnight rollover.

XQRS supplies ECG beat locations; ucddb023 uses five-minute detection blocks with ten-second margins. Beat refinement, RR/EDR rules and normalization are carried over from source training.

## Findings

Waveform models scored all 7,590 candidates. STFT models scored 7,418 (97.7%). Results below use the 7,418 shared minutes:

| Model | AP | AUROC |
|---|---:|---:|
| 2D CNN, RR/EDR | 0.618 | 0.765 |
| Transformer, local attention | 0.552 | 0.685 |
| Transformer, global attention | 0.533 | 0.681 |
| Waveform CNN, bandpass, 5 min | 0.463 | 0.635 |
| Waveform CNN, bandpass, 1 min | 0.457 | 0.654 |
| Waveform CNN, raw, 5 min | 0.424 | 0.592 |
| Waveform CNN, raw, 1 min | 0.334 | 0.514 |

Global attention trailed the 2D CNN by 0.085 AP (95% interval −0.159 to −0.022). The CNN flagged 39.5% of all A minutes versus 24.2% for global attention.

[Timing and ECG audit](alignment_audit.csv) | [Candidates](candidates.csv) | [Predictions](predictions.csv) | [Scores](summary.csv) | [Paired difference](paired_global_vs_cnn.csv)

After producing checkpoints from 19 and 20, run `python src/download.py --dublin`, `python src/dublin_transfer.py prepare`, then `python src/dublin_transfer.py score`.
