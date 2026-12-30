# 27. Context length × RR filtering

Cross 1, 3 and 5 centered minutes with basic and strict RR filtering. Both filters exclude artifact marks and cap interpolation at three seconds. Predict A/N at the start of the middle minute. Use the same STFT CNN, relative EDR power, three epochs and ensemble seeds 42, 123 and 2026.

Rotate through the five grouped folds. Reserve the next fold for cutoff selection (5 wraps to 1); fit on the remaining three. Train all six arms on targets every arm can score, using training-only scaling.

1. **Ranking:** compute pooled AP and AUROC on minutes every arm scores. Compare 1 → 3 and 3 → 5 within each filter.
2. **Alerts:** count true alerts, false positives, scored misses and unscored positives on all complete labeled minutes. Also report the subset with physical support for a five-minute window. Select the highest cutoff that maximizes validation true alerts at ≤50 false positives per 1,000 candidates. Report the observed test rate.

Centered windows and offline beat processing use later ECG.
