"""Summarize how each RR policy changes coverage and ranking metrics."""

import pandas as pd
from filter_sweep import OUTPUT


def run() -> None:
    scores = pd.read_csv(OUTPUT / "comparison.csv")
    coverage = pd.read_csv(OUTPUT / "coverage.csv")
    counts = coverage.groupby("policy").retained.agg(["sum", "count"])
    counts["coverage"] = counts["sum"] / counts["count"]
    counts["x25_minutes"] = coverage[coverage.record == "x25"].groupby(
        "policy"
    ).retained.sum()
    counts.to_csv(OUTPUT / "coverage_summary.csv")
    coverage.groupby(["policy", "label"]).retained.agg(
        ["sum", "count", "mean"]
    ).to_csv(OUTPUT / "coverage_by_label.csv")
    scores.merge(
        counts[["coverage", "x25_minutes"]], left_on="policy", right_index=True
    ).to_csv(OUTPUT / "summary.csv", index=False)


if __name__ == "__main__":
    run()
