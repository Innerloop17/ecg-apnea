# Does stricter RR rejection improve detection? Official split, paired comparison

Basic keeps RR of 0.3–2.0 s. Strict keeps 0.4–2.0 s within 20% of the local mean. Both exclude artifact marks, cap interpolation at three seconds and require five complete minutes of RR/EDR.

Both models use the same 8,189 training targets from 29 learning recordings (folds 2–5), CNN, seed 42, 10 epochs and fixed cutoff of 0.50. Features come from each filter. The original 35 test recordings were reused for this follow-up.

| Official test: 35 x recordings, 17,126 candidate minutes | Basic | Strict |
|---|---:|---:|
| Scored minutes | 14,941 (87.2%) | 10,033 (58.6%) |
| Correct alerts / 6,525 expert A | 4,414 (67.6%) | 2,559 (39.2%) |
| Scored false negatives | 1,089 | 715 |
| A minutes with no score | 1,022 | 3,251 |
| False positives | 679 | 540 |

Basic filtering flagged **1,855 more A minutes** with **139 more false positives**. On the 10,033 test minutes both scored, basic vs. strict AP was 0.9001 vs. 0.8973 and AUROC was 0.9380 vs. 0.9358.

[Training target IDs](training_minutes.csv) · [Paired test scores, including abstentions](test_predictions.csv) · [Metrics](summary.csv) · [Study split map](../../splits.md)

After building the experiment 23 beat caches, run `python src/paired_rr_filter.py` from the repository root. This writes only this subdirectory; the original two ablations are unchanged.
