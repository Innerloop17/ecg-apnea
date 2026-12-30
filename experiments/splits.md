# Evaluation splits

| Experiments | Split |
|---|---|
| 01–16, 18–20, 26–27 | Apnea-ECG: 68 recordings in five folds, grouped by 30 inferred participants. Duplicate copies c06 and x35 were removed. |
| 17 | Eight recordings with measured breathing; no classifier split. |
| 23–24 | Official Apnea-ECG split: 35 learning recordings (a/b/c) and 35 test recordings (x), with duplicates retained. |
| 21–22, 25 | External test on 25 Dublin recordings. Models from 21–22 used the inferred-group protocol; 25 used the official learning set. |

Some recordings in different official sets share the same age, sex, height and weight. The grouped split keeps those recordings in the same fold.

[Inferred groups and folds](../results/manifest.csv) | [Official assignments](24_official_split_seeds/record_split.csv)
