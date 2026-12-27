"""Common cohort and out-of-fold outputs for the model extensions."""

from pathlib import Path

import pandas as pd
import yaml

from audit import KEYS
from context_length import paired_deltas
from evaluate import metrics


def inputs():
    settings = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))
    baseline = pd.read_csv("experiments/07_cnn2d_relative_edr_power/predictions.csv")
    return settings, baseline.sort_values(["record", "minute"]).reset_index(drop=True)


def save_scores(folder, baseline, rows):
    folder.mkdir(exist_ok=True)
    rows.to_csv(folder / "predictions.csv", index=False)
    scores = [dict(fold=int(fold), **metrics(part)) for fold, part in rows.groupby("fold")]
    overall = metrics(rows)
    pd.DataFrame(scores + [dict(fold="pooled", **overall)]).to_csv(
        folder / "metrics.csv", index=False
    )
    paired = pd.concat(
        [baseline.assign(version="reference"), rows.assign(version="candidate")]
    )
    paired_deltas(paired, "version", "candidate", "reference").to_csv(
        folder / "paired_difference.csv", index=False
    )
    print(overall, flush=True)
