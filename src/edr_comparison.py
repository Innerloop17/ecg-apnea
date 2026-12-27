"""Paired changes in AP, resampling whole inferred participants at fixed predictions."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from audit import KEYS
from experiments import ROOT, NAMES

pairs = [
    ("06_cnn1d_centered_edr", NAMES[1]),
    ("06_cnn1d_centered_edr", NAMES[2]),
    ("07_cnn2d_relative_edr_power", NAMES[3]),
    ("07_cnn2d_relative_edr_power", NAMES[4]),
]
for experiment, reference in pairs:
    rows = pd.read_csv(ROOT / experiment / "predictions.csv")
    comparison = pd.read_csv(ROOT / reference / "predictions.csv")
    paired = rows.merge(
        comparison,
        on=KEYS,
        how="inner",
        validate="one_to_one",
        suffixes=("_new", "_ref"),
    )
    groups, codes = np.unique(paired.group, return_inverse=True)
    truth = paired.label.to_numpy()
    scores = paired[["probability_new", "probability_ref"]].to_numpy().T
    rng = np.random.default_rng(42)
    changes = []
    for _ in range(500):
        weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)))[
            codes
        ]
        new, old = [
            average_precision_score(truth, s, sample_weight=weights) for s in scores
        ]
        changes.append(new - old)
    low, high = np.percentile(changes, [2.5, 97.5])
    ap_new, ap_old = [average_precision_score(truth, s) for s in scores]
    result = dict(
        reference=reference,
        paired_minutes=len(paired),
        groups=len(groups),
        delta_AP=ap_new - ap_old,
        lower=low,
        upper=high,
    )
    pd.DataFrame([result]).to_csv(
        ROOT / experiment / f"compare_{reference}.csv", index=False
    )
    print(experiment, result, flush=True)
