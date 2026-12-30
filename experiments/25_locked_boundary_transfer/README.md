# 25. Does the locked ECG decision transfer to Dublin?

With the frozen STFT ensemble and cutoff of 0.30339849, 23.2% of Dublin alerts matched an expert event active at minute start. Fitting and cutoff selection used Apnea-ECG only. Dublin was previously evaluated in experiments 21–22.

We aligned [Dublin event times](https://physionet.org/content/ucddb/1.0.0/) to the EDF clock. The primary label is A if an apnea or hypopnea is active at minute start, as in the [source label rule](https://archive.physionet.org/physiobank/database/apnea-ecg/annotations.shtml). Eligible minutes have a full five-minute window and known stage at the boundary. Sleep-only requires both half-minute epochs to be sleep. XQRS supplies beat locations; the rest of the source pipeline stays fixed.

| Population and target | Scored / eligible | Scored A prevalence | Pooled AP | PR-AUC | AUROC | Within-night AP | False positives / 1,000 eligible |
|---|---:|---:|---:|---:|---:|---:|---:|
| Known wake/sleep; event at boundary (primary) | 9,777 / 10,284 | 10.4% | 0.2593 | 0.2587 | 0.7185 | 0.2343 | 132.2 |
| Same minutes; any event overlap | 9,777 / 10,284 | 27.7% | 0.5414 | 0.5413 | 0.7267 | 0.4924 | 76.5 |
| Sleep only; event at boundary | 7,418 / 7,590 | 11.5% | 0.2939 | 0.2933 | 0.7282 | 0.2619 | 120.9 |
| Sleep only; any event overlap | 7,418 / 7,590 | 30.9% | 0.6013 | 0.6012 | 0.7437 | 0.5471 | 58.5 |

On 25 nights the start rule gave 410 true positives, 1,360 false positives, 7,399 true negatives and 608 scored misses. Another 22 A and 485 N minutes received no score. Of the 1,360 false positives under the start rule, 573 had an event later in the minute.

## What did the model respond to?

Gold bands mark expert events; the dotted line is the target time. The heatmap gives the score change when RR or EDR frames are replaced by their training mean. Each 32-second frame is assigned by its center.

- [Correct alert, Dublin minute 295](ucddb002_m295_true_positive.png): expert apnea 05:05:49–05:06:05, score 0.331. Masking target RR lowered the score by 0.242.
- [Missed event, Dublin minute 226](ucddb002_m226_false_negative.png): expert apnea 03:57:04–03:57:23, score 0.143.
- [Unlabeled source minute, a04 minute 492](a04_m492_no_reference.png): score 0.639; expert minute labels end at 491. The figure shows measured airflow, chest effort and oxygen saturation.

[Frozen model identifier](source_lock.json) · [Decision and ranking metrics](summary.csv) · [All scored and unscored targets](predictions.csv) · [Per-night results](within_night.csv) · [Clock and staging audit](alignment.csv) · [Event example timings](event_examples.csv) · [Masking score changes](context_attribution.csv) · [Unlabeled example](unlabeled_example.csv)
