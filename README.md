# Minute-level apnea classification from single-lead ECG

This study compares ECG window lengths and beat-interval filters for minute-level apnea detection. Models were evaluated on [Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/) and tested on the independent [Dublin cohort](https://physionet.org/content/ucddb/1.0.0/).

More context improved ranking on matched minutes. Under strict RR filtering, three-minute windows yielded more true positives than five-minute windows. The locked source model transferred poorly to Dublin despite scoring most eligible minutes.

[Experiments and reproduction](experiments/README.md) | [Evaluation splits](experiments/splits.md)

## Open questions

- Are five minutes of ECG already available at prediction time as useful as five minutes that include future ECG?
  We tested different window lengths, but all windows were centered. This comparison would keep the window at five minutes and use only ECG recorded before prediction in one version.
- In annotated Holter recordings, how does atrial fibrillation affect beat filtering, coverage, and apnea detection?
- Can Holter ECG distinguish obstructive from central events, and does performance vary by sleep stage?
