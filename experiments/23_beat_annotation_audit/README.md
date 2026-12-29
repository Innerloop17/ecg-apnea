# 23. Which rejected intervals matter?

See the [direct basic–strict comparison](paired_basic_strict/) for the run with one cutoff and identical training minutes.

These two comparisons each match training and validation minutes within the pair. All models use the STFT CNN, seed 42 and 10 epochs. Each cutoff maximizes validation balanced accuracy. The test set is the same 35 official recordings.

| Test policy | Scored / 17,126 | Coverage | Correct A alerts / 6,525 A | Scored but missed A | A with no score | False positives |
|---|---:|---:|---:|---:|---:|---:|
| Archived beat extraction | 15,080 | 88.1% | 4,852 | 689 | 984 | 1,134 |
| Exclude artifact marks | 14,941 | 87.2% | 4,810 | 693 | 1,022 | 1,071 |
| Strict RR rejection, artifacts excluded | 10,033 | 58.6% | 3,095 | 179 | 3,251 | 1,927 |
| Strict, but keep RR ending in an annotated minute | 15,991 | 93.4% | 5,320 | 700 | 505 | 1,521 |

Removing [QRS artifact marks](https://archive.physionet.org/physiobank/database/apnea-ecg/annotations.shtml) changed AP from 0.9213 to 0.9218 on 14,941 shared test minutes. It left 38 additional A minutes unscored overall.

The strict rule retains RR of 0.4–2.0 s within 20% of the mean of up to 20 plausible neighbours on either side. The override keeps a rejected RR when its ending beat is in a minute labeled A or N. Both runs keep the three-second interpolation limit. On 10,033 shared minutes AP was 0.8973 vs. 0.9010, and the override flagged 229 fewer true positives. Across all candidates it flagged 81.5% of A minutes vs. 47.4% for strict filtering.

The override restored 121,308 of 121,897 strictly rejected intervals. It uses label availability and was evaluated retrospectively.

There were 5,346 artifact marks among 2,275,788 entries. The legacy rebuild matched all 68 available caches. The [12-second traces](beat_audit.png) compare published marks with XQRS (±100 ms): x25 had 3 vs. 15 detections with zero matches; all 12 matched in a04.

[Per-record audit](beat_audit.csv) · [ECG excerpt counts](audit_excerpts.csv) · [Coverage by class](coverage.csv) · [Matched and native results, including PR-AUC and operating points](test_summary.csv) · [Per-minute decisions and scores](test_predictions.csv)
