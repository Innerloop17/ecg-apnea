# Minute-level apnea classification from single-lead ECG

Does a longer ECG window help detect more apnea-associated minutes, or just improve ranking on the minutes that pass beat filtering? This study compares 1-, 3-, and 5-minute windows on [PhysioNet Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/) and tests a source-trained model on the independent [Dublin cohort](https://physionet.org/content/ucddb/1.0.0/).

## Results

![Longer windows improve average precision on shared minutes but reduce coverage, especially under strict beat filtering.](experiments/27_context_rr_factorial/context_and_filter.png)

In the [context and filtering experiment](experiments/27_context_rr_factorial/README.md), most of the average precision (AP) gain came from going from 1 to 3 minutes. Under strict filtering, going from 3 to 5 minutes improved AP from **0.764 to 0.778** on the same 18,972 minutes, but coverage dropped from **64.0% to 56.9%** across all 33,322 labeled candidates. Coverage is the share of candidate minutes that received a score.

The table below is a **separate evaluation** of the same frozen spectrogram CNN and cutoff on the official Apnea-ECG test recordings and in Dublin. No Dublin data were used to fit the model or choose the cutoff.

| Evaluation | AP | AUROC | Coverage | Positive minutes detected |
|---|---:|---:|---:|---:|
| [Apnea-ECG official test split](experiments/24_official_split_seeds/README.md) | 0.927 | 0.950 | 87.2% | 5,070 / 6,525 (77.7%) |
| [Dublin, event active at minute start](experiments/25_locked_boundary_transfer/README.md) | 0.259 | 0.718 | 95.1% | 410 / 1,040 (39.4%) |

AP and AUROC use scored minutes. The last column also counts positive minutes without a score in the denominator. The target is an apnea-associated minute, not a patient-level diagnosis.

## Setup

From the repository root, create a Python 3.10 environment:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

In Bash, the equivalents are `python3.10 -m venv .venv` and `source .venv/bin/activate`.

The saved GPU runs used [PyTorch 2.7.1 with CUDA 11.8](https://pytorch.org/get-started/previous-versions/). On Windows or Linux:

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pytest -q
```

For a CPU installation on Windows or Linux, replace `cu118` with `cpu`. The baseline supports CPU; an NVIDIA GPU is recommended for the full experiment suite. The tests do not require downloaded ECG recordings.

## Reproduce the baseline and figure

```sh
# Download Apnea-ECG, train the LightGBM and 1D CNN baselines, and score them.
python src/download.py
python src/train.py
python src/evaluate.py

# Rebuild beat intervals and run the window-length comparison.
python src/beat_symbol_audit.py
python src/context_rr_factorial.py
python src/context_rr_summary.py
```

Baseline outputs are written to [`results/`](results/). The comparison outputs and figure are in [experiment 27](experiments/27_context_rr_factorial/). Retraining can overwrite the saved results. Raw data and model weights are not included.

[Experiment index and Dublin instructions](experiments/README.md) · [Evaluation splits](experiments/splits.md) · [Study settings](configs/study.yaml)

## Open questions

- Are five minutes of ECG already available at prediction time as useful as five minutes that include future ECG?
  We tested different window lengths, but all windows were centered. This comparison would keep the window at five minutes and use only ECG recorded before prediction in one version.
- In annotated Holter recordings, how does atrial fibrillation affect beat filtering, coverage, and apnea detection?
- Can Holter ECG distinguish obstructive from central events, and does performance vary by sleep stage?
