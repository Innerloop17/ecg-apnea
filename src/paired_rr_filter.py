"""Compare basic and strict RR filtering on the original challenge recording split."""

import pandas as pd

from beat_symbol_audit import CACHE, OUTPUT
from official_split_study import (
    KEYS,
    deterministic_setup,
    feature_maps,
    fit,
    performance,
    source_candidates,
)

CUTOFF = 0.5


def run():
    candidates = source_candidates()
    shared_coverage = candidates.clean & candidates.strict
    train = candidates.fold.gt(1) & shared_coverage
    official_test = candidates.split.eq("test")
    folder = OUTPUT / "paired_basic_strict"
    folder.mkdir(parents=True, exist_ok=True)
    candidates.loc[train, KEYS + ["fold"]].to_csv(folder / "training_minutes.csv", index=False)
    test_rows = candidates.loc[official_test, KEYS + ["label", "clean", "strict"]].copy()
    summary = []
    for policy in ("clean", "strict"):
        selected = train | (official_test & candidates[policy])
        rows = candidates.loc[selected].reset_index(drop=True)
        maps = feature_maps(rows, CACHE / policy, "stft")
        test = rows.split.eq("test")
        scores = fit(maps, rows, ~test, test, seed=42)
        del maps
        test_rows.loc[test_rows[policy], policy + "_score"] = scores
        results = test_rows.assign(probability=test_rows[policy + "_score"])
        shared = results[results.clean & results.strict]
        for scope, part in (("all_candidates", results), ("common", shared)):
            metrics, _ = performance(part, threshold=CUTOFF)
            summary.append(dict(policy=policy, scope=scope, fit_minutes=int(train.sum()), **metrics))
    test_rows.to_csv(folder / "test_predictions.csv", index=False)
    pd.DataFrame(summary).to_csv(folder / "summary.csv", index=False)


if __name__ == "__main__":
    deterministic_setup()
    run()
