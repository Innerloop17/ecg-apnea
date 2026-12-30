# 27. How do context and RR filtering interact?

The six arms share the same training targets. We measured ranking on commonly scored minutes and alert counts on all labeled candidates. See the [protocol](protocol.md).

Intervals resample the 30 inferred groups 2,000 times with scores and cutoffs fixed. The interaction subtracts the basic-filter context effect from the strict-filter effect.

## Results

The matched set contained 18,972 minutes. The full evaluation contained 33,322 labeled target minutes from 68 recordings, including 13,057 positives. Coverage and alert counts below refer to the full evaluation.

| RR filter | Context | Matched AP | Matched AUROC | Coverage | A minutes flagged | Unscored A | False positives / 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basic | 1 min | 0.615 | 0.742 | 93.0% | 4,325 (33.1%) | 1,148 | 63.0 |
| Basic | 3 min | 0.756 | 0.837 | 89.3% | 6,799 (52.1%) | 1,676 | 65.8 |
| Basic | 5 min | 0.769 | 0.843 | 86.6% | 7,091 (54.3%) | 2,040 | 72.6 |
| Strict | 1 min | 0.629 | 0.748 | 75.9% | 3,720 (28.5%) | 4,477 | 58.8 |
| Strict | 3 min | 0.764 | 0.840 | 64.0% | 4,891 (37.5%) | 5,985 | 68.1 |
| Strict | 5 min | 0.778 | 0.845 | 56.9% | 4,713 (36.1%) | 6,774 | 74.0 |

Most of the AP gain came from 1 → 3 minutes. Extending 3 → 5 added 0.013 AP with basic filtering and 0.014 with strict filtering.

Extending 3 → 5 minutes flagged 292 more A minutes with basic filtering and 178 fewer with strict filtering. The difference was −3.60 percentage points (paired 95% interval −6.40 to −1.18). Each individual interval included zero. Restricting the analysis to minutes with full five-minute ECG support gave the same directions.

All thresholds met the same validation limit of 50 false positives per 1,000 candidate minutes. On the test folds, the rates were 58.8–74.0 false positives per 1,000, so they were not equal.

## Reproduce

After the baseline and experiment 23 beat caches, run:

```sh
python src/context_rr_factorial.py
python src/context_rr_summary.py
```

[Results by condition and evaluation population](summary.csv) · [Validation cutoffs and training counts](calibration.csv) · [Test-fold predictions](predictions.csv.gz) · [Paired contrasts](paired_effects.csv) · [Figure](context_and_filter.png)
