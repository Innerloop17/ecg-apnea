"""Summarize the matched filter comparison without changing the original results."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from literature_filter import OUTPUT

coverage = pd.read_csv(OUTPUT / "coverage.csv")
sensitivity = coverage.groupby("max_gap_s").retained.agg(["sum", "count"])
sensitivity["fraction"] = sensitivity["sum"] / sensitivity["count"]
sensitivity.to_csv(OUTPUT / "gap_sensitivity.csv")
x25 = (
    coverage[coverage.record == "x25"]
    .groupby("max_gap_s")
    .retained.agg(["sum", "count"])
)
x25.to_csv(OUTPUT / "x25_coverage.csv")
print("Coverage:", sensitivity.to_string(), "x25:", x25.to_string(), sep="\n")

scores = pd.read_csv(OUTPUT / "metrics.csv")
print(scores[scores.fold == "pooled"].to_string(index=False))
rows = pd.read_csv(OUTPUT / "predictions.csv")
wide = rows.pivot(
    index=["record", "minute", "label", "group", "fold"],
    columns="model",
    values="probability",
)
truth = wide.index.get_level_values("label")
groups, codes = np.unique(wide.index.get_level_values("group"), return_inverse=True)
rng = np.random.default_rng(42)
changes = []
for _ in range(500):
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)))[codes]
    changes.append(
        average_precision_score(truth, wide.published_rr, sample_weight=weights)
        - average_precision_score(truth, wide.original, sample_weight=weights)
    )
delta = average_precision_score(truth, wide.published_rr) - average_precision_score(
    truth, wide.original
)
low, high = np.percentile(changes, [2.5, 97.5])
pd.DataFrame(
    [
        dict(
            delta_AP=delta,
            low=low,
            high=high,
            shared_minutes=len(wide),
            inferred_groups=len(groups),
        )
    ]
).to_csv(OUTPUT / "paired_difference.csv", index=False)
