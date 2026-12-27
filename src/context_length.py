"""Compare three and five minutes of context at a one-minute stride."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from audit import KEYS, annotated_minutes
from evaluate import metrics
from experiments import spectral_network
from literature_filter import to_spectrogram
from train import predict_cnn

OUTPUT = Path("experiments/10_context_length")
BASELINE = Path("experiments/07_cnn2d_relative_edr_power/predictions.csv")


def prepare(baseline, folder):
    cohorts, coverage = [], []
    for record, part in baseline.groupby("record"):
        channels = np.load(f"cache/{record}.npy")
        for radius in (1, 2):
            rows = annotated_minutes(folder, record, radius)
            length = 2 * radius + 1
            rows["context"] = length
            starts = (rows.minute.to_numpy() - radius) * 240
            rows["retained"] = [
                np.isfinite(channels[:, start : start + 240 * length]).all()
                for start in starts
            ]
            coverage.append(rows)
            if radius == 1:
                cohorts.append(
                    rows[rows.retained].assign(
                        group=part.group.iloc[0], fold=part.fold.iloc[0]
                    )
                )
    return pd.concat(cohorts, ignore_index=True), pd.concat(coverage, ignore_index=True)


def fit_three_minutes(rows, settings):
    rows = rows.sort_values(["record", "minute"]).reset_index(drop=True)
    windows = []
    for record, part in rows.groupby("record", sort=False):
        channels = np.load(f"cache/{record}.npy")
        windows.extend(
            channels[:, (minute - 1) * 240 : (minute + 2) * 240]
            for minute in part.minute
        )
    inputs = to_spectrogram(torch.from_numpy(np.stack(windows)))
    labels = torch.tensor(rows.label.to_numpy(), dtype=torch.float32)
    rows["probability"] = np.nan
    for fold in sorted(rows.fold.unique()):
        train = np.flatnonzero(rows.fold != fold)
        test = np.flatnonzero(rows.fold == fold)
        rows.loc[test, "probability"] = predict_cnn(
            inputs, labels, train, test, settings, spectral_network
        )
        print(f"Finished 3-minute fold {int(fold)}", flush=True)
    return rows


def paired_deltas(matched, comparison="context", candidate=3, reference=5):
    paired = matched.pivot(index=KEYS, columns=comparison, values="probability")
    truth = paired.index.get_level_values("label")
    groups, codes = np.unique(
        paired.index.get_level_values("group"), return_inverse=True
    )
    rng = np.random.default_rng(42)
    results = []
    for metric, score in (("AP", average_precision_score), ("AUROC", roc_auc_score)):
        observed = score(truth, paired[candidate]) - score(truth, paired[reference])
        deltas = []
        for _ in range(500):
            counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)))
            weights = counts[codes]
            deltas.append(
                score(truth, paired[candidate], sample_weight=weights)
                - score(truth, paired[reference], sample_weight=weights)
            )
        low, high = np.percentile(deltas, [2.5, 97.5])
        results.append(dict(metric=metric, delta=observed, low=low, high=high))
    return pd.DataFrame(results)


def run():
    OUTPUT.mkdir(exist_ok=True)
    settings = yaml.safe_load(
        Path("configs/study.yaml").read_text(encoding="utf-8-sig")
    )
    baseline = pd.read_csv(BASELINE)
    candidates, coverage = prepare(baseline, Path(settings["data"]))
    coverage.to_csv(OUTPUT / "coverage.csv", index=False)
    matched = candidates.merge(baseline[KEYS], on=KEYS, validate="one_to_one")
    predictions = {
        ("matched", 3): fit_three_minutes(matched, settings),
        ("native", 3): fit_three_minutes(candidates, settings),
        ("matched", 5): baseline,
        ("native", 5): baseline,
    }
    rows = pd.concat(
        [
            part.assign(protocol=protocol, context=context)
            for (protocol, context), part in predictions.items()
        ],
        ignore_index=True,
    )
    rows[KEYS + ["protocol", "context", "probability"]].to_csv(
        OUTPUT / "predictions.csv", index=False
    )
    results = []
    for (protocol, context), part in rows.groupby(["protocol", "context"]):
        fold_scores = [
            dict(fold=int(fold), **metrics(test)) for fold, test in part.groupby("fold")
        ]
        results.extend(
            dict(protocol=protocol, context=context, **result)
            for result in fold_scores + [dict(fold="pooled", **metrics(part))]
        )
    pd.DataFrame(results).to_csv(OUTPUT / "metrics.csv", index=False)
    paired_deltas(rows[rows.protocol == "matched"]).to_csv(
        OUTPUT / "paired_difference.csv", index=False
    )
    transitions = coverage[coverage.context == 3][
        ["record", "minute", "label", "transition"]
    ]
    annotated = rows[rows.protocol == "matched"].drop(
        columns="transition", errors="ignore"
    )
    annotated = annotated.merge(
        transitions, on=["record", "minute", "label"], validate="many_to_one"
    )
    pd.DataFrame(
        [
            dict(context=context, transition=transition, **metrics(part))
            for (context, transition), part in annotated.groupby(
                ["context", "transition"]
            )
        ]
    ).to_csv(OUTPUT / "transitions.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
