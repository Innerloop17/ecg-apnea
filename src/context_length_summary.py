"""Summarize coverage by context length."""

import pandas as pd

from context_length import OUTPUT


def run():
    coverage = pd.read_csv(OUTPUT / "coverage.csv")
    centers = coverage.pivot(
        index=["record", "minute", "label"], columns="context", values="retained"
    )
    common = centers.dropna()
    summaries = []
    for context in (3, 5):
        for scope, rows in (
            ("native", centers[context].dropna()),
            ("same_centers", common[context]),
        ):
            summaries.append(
                dict(
                    context=context,
                    scope=scope,
                    available=len(rows),
                    retained=int(rows.sum()),
                    coverage=float(rows.mean()),
                )
            )
    pd.DataFrame(summaries).to_csv(OUTPUT / "coverage_summary.csv", index=False)
    grouped = coverage.groupby(["context", "record", "label"]).retained.agg(
        ["size", "sum", "mean"]
    )
    grouped.rename(
        columns={"size": "available", "sum": "retained", "mean": "coverage"}
    ).to_csv(OUTPUT / "coverage_by_record_and_label.csv")


if __name__ == "__main__":
    run()
