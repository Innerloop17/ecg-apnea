"""Summarize paired context effects and plot the six factorial conditions."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from context_rr_factorial import OUTPUT


def ap_by_draw(rows, group_index, draws):
    ranked = rows.sort_values("probability", ascending=False)
    labels = ranked.label.to_numpy()
    scores = ranked.probability.to_numpy()
    last_ties = np.r_[scores[:-1] != scores[1:], True]
    codes = ranked.group.map(group_index).to_numpy()
    results = []
    for draw in draws:
        weights = draw[codes]
        positives = (weights * labels).cumsum()[last_ties]
        total = weights.cumsum()[last_ties]
        precision = positives / np.maximum(total, 1)
        results.append(np.sum(precision * np.diff(positives, prepend=0)) / positives[-1])
    return np.asarray(results)


def sample_metrics(arm, groups, group_index, draws):
    positive = arm.label.eq(1)
    counts = arm.assign(positive=positive, predicted=arm.probability.notna(),
                        tp=arm.alert & positive, fp=arm.alert & ~positive)
    by_group = counts.groupby("group")
    group_counts = by_group[["positive", "predicted", "tp", "fp"]].sum().assign(candidates=by_group.size())
    positive, scored, tp, fp, candidates = (draws @ group_counts.loc[groups]).to_numpy().T
    return {
        "common_AP": ap_by_draw(arm[arm.common], group_index, draws),
        "coverage": scored / candidates,
        "all_a_flagged": tp / positive,
        "false_alerts_per_1000": 1000 * fp / candidates,
    }


def paired_results(rows):
    groups = sorted(rows.group.unique())
    n = len(groups)
    group_index = {group: index for index, group in enumerate(groups)}
    bootstrap = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=2000)
    draws = np.vstack((np.ones(n, dtype=int), bootstrap))
    models = {key: sample_metrics(arm, groups, group_index, draws)
              for key, arm in rows.groupby(["policy", "context"])}
    results = []
    for shorter, longer in ((1, 3), (3, 5)):
        for metric in models[("basic", 1)]:
            differences = {
                policy: models[(policy, longer)][metric] - models[(policy, shorter)][metric]
                for policy in ("basic", "strict")
            }
            differences["interaction"] = differences["strict"] - differences["basic"]
            for policy, values in differences.items():
                low, high = np.percentile(values[1:], (2.5, 97.5))
                results.append(dict(policy=policy, contrast=f"{longer}-{shorter}", metric=metric,
                                    difference=values[0], lower_95=low, upper_95=high))
    return pd.DataFrame(results)


def plot_results(summary):
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6), layout="constrained")
    panels = [
        ("common", "AP", "A   AP on shared minutes", 1),
        ("all_candidates", "coverage", "B   Eligible minutes scored (%)", 100),
        ("all_candidates", "all_a_flagged", "C   All reference A minutes alerted (%)", 100),
        ("all_candidates", "false_alerts_per_1000", "D   False alerts per 1,000 candidates", 1),
    ]
    for ax, (scope, metric, title, multiplier) in zip(axes.flat, panels):
        for policy, color, marker in (("basic", "#205c77", "o"), ("strict", "#ac502c", "s")):
            data = summary[(summary.policy == policy) & (summary.scope == scope)].sort_values("context")
            ax.plot(data.context, data[metric] * multiplier, color=color, marker=marker,
                    lw=2, label=policy.capitalize())
        ax.set(title=title, xticks=[1, 3, 5], xlabel="Centered context (minutes)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    axes[0, 0].legend(frameon=False)
    fig.savefig(OUTPUT / "context_and_filter.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    paired_results(pd.read_csv(OUTPUT / "predictions.csv.gz")).to_csv(OUTPUT / "paired_effects.csv", index=False)
    plot_results(pd.read_csv(OUTPUT / "summary.csv"))
