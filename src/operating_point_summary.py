"""Summarize thresholded outcomes, keeping abstentions separate from negatives."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from operating_points import MODELS, OUTPUT


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


def score(rows):
    positive = rows.label.eq(1)
    alert = rows.decision.eq("alert")
    quiet = rows.decision.eq("no_alert")
    abstained = rows.decision.eq("abstain")
    tp = int((positive & alert).sum())
    tn = int((~positive & quiet).sum())
    fp = int((~positive & alert).sum())
    fn = int((positive & quiet).sum())
    no_score_a = int((positive & abstained).sum())
    no_score_n = int((~positive & abstained).sum())
    eligible = rows[~abstained]
    return dict(
        candidates=len(rows), eligible=len(eligible), candidate_positives=int(positive.sum()),
        tp=tp, fp=fp, tn=tn, fn=fn, no_score_a=no_score_a, no_score_n=no_score_n,
        AP=average_precision_score(eligible.label, eligible.probability),
        AUROC=roc_auc_score(eligible.label, eligible.probability),
        sensitivity=ratio(tp, tp + fn),
        specificity=ratio(tn, tn + fp),
        precision=ratio(tp, tp + fp),
        coverage=ratio(len(eligible), len(rows)),
        positive_coverage=ratio(tp + fn, positive.sum()),
        all_candidate_sensitivity=ratio(tp, positive.sum()),
        false_alerts_per_1000=1000 * ratio(fp, len(rows)),
    )


def compare_filters(original, strict):
    counts = []
    for rows in (original, strict):
        rows = rows.assign(
            detected=rows.label.eq(1) & rows.decision.eq("alert"),
            false_alert=rows.label.eq(0) & rows.decision.eq("alert"),
            minute_count=1,
        )
        counts.append(
            rows.groupby("group")[["detected", "label", "false_alert", "minute_count"]].sum()
            .sort_index().to_numpy()
        )
    n_groups = len(counts[0])
    rng = np.random.default_rng(42)
    weights = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=500)
    weights = np.vstack([np.ones(n_groups), weights])
    old, adapted = [weights @ matched for matched in counts]
    deltas = {
        "all_candidate_sensitivity": adapted[:, 0] / adapted[:, 1] - old[:, 0] / old[:, 1],
        "false_alerts_per_1000": 1000 * (adapted[:, 2] / adapted[:, 3] - old[:, 2] / old[:, 3]),
    }
    return pd.DataFrame([
        dict(metric=metric, delta=values[0], low=np.percentile(values[1:], 2.5),
             high=np.percentile(values[1:], 97.5))
        for metric, values in deltas.items()
    ])


def draw(rows, destination=OUTPUT / "threshold_outcomes.png"):
    fig, (positive, false_alerts) = plt.subplots(
        1, 2, figsize=(7.1, 2.75), sharey=True, width_ratios=(2.0, 1.0), layout="constrained"
    )
    y = np.arange(len(rows))
    total = rows.candidate_positives.to_numpy()
    left = np.zeros(len(rows))
    for column, label, color, ink in (
        ("tp", "Alert on A", "#225b91", "white"),
        ("fn", "A scored, no alert", "#a94e25", "white"),
        ("no_score_a", "A not scored", "#dddddd", "#243746"),
    ):
        width = 100 * rows[column].to_numpy() / total
        positive.barh(y, width, left=left, color=color, height=.67, label=label)
        for i, length in enumerate(width):
            if length >= 9:
                positive.text(left[i] + length / 2, i, f"{length:.1f}%", ha="center",
                              va="center", color=ink, fontsize=8)
        left += width
    positive.set(xlabel="Share of all A candidates (%)",
                 yticks=y, yticklabels=[MODELS[name] for name in rows.model], xlim=(0, 100))
    positive.invert_yaxis()

    bars = false_alerts.barh(y, rows.false_alerts_per_1000, height=.52, color="#626262")
    false_alerts.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    false_alerts.set(xlabel="False alerts per 1,000 candidates",
                     xlim=(0, rows.false_alerts_per_1000.max() * 1.22))
    for axis, letter in ((positive, "a"), (false_alerts, "b")):
        axis.set_title(letter, loc="left", weight="bold", fontsize=9)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = positive.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncols=3, fontsize=7.5)
    fig.savefig(destination, dpi=300, facecolor="white")
    plt.close(fig)


def run():
    pooled, folds, decisions = [], [], {}
    for model in MODELS:
        rows = pd.read_csv(OUTPUT / model / "decisions.csv")
        decisions[model] = rows
        pooled.append(dict(model=model, **score(rows)))
        folds.extend(dict(model=model, fold=int(fold), **score(part))
                     for fold, part in rows.groupby("fold"))
    results = pd.DataFrame(pooled)
    results.to_csv(OUTPUT / "summary.csv", index=False)
    pd.DataFrame(folds).to_csv(OUTPUT / "fold_metrics.csv", index=False)
    compare_filters(decisions["stft"], decisions["stft_strict"]).to_csv(
        OUTPUT / "paired_filter_difference.csv", index=False
    )
    draw(results)
    print(results[["model", "sensitivity", "specificity", "precision",
                   "coverage", "all_candidate_sensitivity"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    run()
