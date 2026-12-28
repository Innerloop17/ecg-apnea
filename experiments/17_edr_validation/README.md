# 17 · Does ECG-derived respiration match measured breathing?

We compared R-wave amplitude EDR with chest effort, abdominal effort and oronasal airflow in eight [Apnea-ECG recordings](https://physionet.org/content/apnea-ecg/1.0.0/): a01–a04, b01 and c01–c03.

We aligned the signals at 4 Hz, filtered them at 0.08–0.50 Hz and compared complete one-minute blocks. Missing or flat traces were excluded per reference.

- **Waveform:** absolute Pearson correlation at zero lag; best absolute correlation within ±2 seconds as a separate estimate.
- **Rhythm:** fraction of minutes where the strongest spectral peaks were within 2 breaths/min.

## Findings

Of 11,889 minute–reference pairs, 10,411 were usable. The table shows medians across the eight nights.

| Reference | Median absolute correlation, zero lag | Median best absolute correlation, ±2 s | Dominant frequencies within 2 breaths/min |
|---|---:|---:|---:|
| Chest effort | 0.248 | 0.381 | 52.3% |
| Abdominal effort | 0.197 | 0.382 | 51.8% |
| Oronasal airflow | 0.187 | 0.377 | 52.1% |

Median airflow correlation was 0.296 in N minutes and 0.130 in A minutes.

EDR tracked the measured waveforms weakly. A separate lag search for every minute raised the correlations.

| Output | Contents |
|---|---|
| [Agreement by recording](by_record.csv) | Eight nights × three references |
| [Agreement by recording and label](by_record_and_label.csv) | Separate estimates for A and N minutes |
| [Minute-level results](minute_agreement.csv) | Correlations, estimated lag, spectral peaks, and coverage |
| [Across-night comparison](agreement_by_record.png) | Waveform and rhythm agreement side by side |
| [Aligned traces](aligned_example.png) | A normal minute from a01 with chest correlation near the median among N minutes with all three sensors usable; no polarity flip or time shift |

## Reproduce

With the baseline EDR cache, run `python src/download.py --respiration`, then `python src/edr_validation.py`.
