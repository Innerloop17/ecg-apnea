"""Summarize fixed GPU checkpoints and paired changes with training budget."""

import matplotlib.pyplot as plt
import pandas as pd

from context_length import paired_deltas
from gpu_training_budget import EPOCHS, OUTPUT

LABELS = {
    "cnn1d_rr_edr": "1D CNN: RR + EDR",
    "cnn1d_rr": "1D CNN: RR only",
    "cnn2d_relative_edr": "2D CNN: RR + relative EDR",
    "spectral_vit": "Vision Transformer",
}


def run():
    pooled, deltas, final_predictions = [], [], []
    for model in LABELS:
        folder = OUTPUT / model
        scores = pd.read_csv(folder / "metrics.csv").query('fold == "pooled"')
        times = pd.read_csv(folder / "training.csv").groupby("epoch").fit_seconds.sum()
        pooled.append(scores.assign(model=model, fit_seconds=scores.epoch.map(times)))
        part = pd.read_csv(folder / "predictions.csv")
        final_predictions.append(part[part.epoch == EPOCHS[-1]])
        paired = part[part.epoch.isin((EPOCHS[0], EPOCHS[-1]))]
        deltas.append(paired_deltas(paired, "epoch", EPOCHS[-1], EPOCHS[0]).assign(model=model))
    results = pd.concat(pooled, ignore_index=True)
    results[["model", "epoch", "minutes", "AP", "AUROC", "fit_seconds"]].to_csv(
        OUTPUT / "summary.csv", index=False
    )
    pd.concat(deltas, ignore_index=True).to_csv(OUTPUT / "paired_30_vs_3.csv", index=False)

    final_rows = pd.concat(final_predictions, ignore_index=True)
    reference = "cnn2d_relative_edr"
    model_deltas = []
    for model in sorted(LABELS.keys() - {reference}):
        pair = final_rows[final_rows.model.isin((model, reference))]
        compared = paired_deltas(pair, "model", model, reference)
        model_deltas.append(compared.assign(model=model, reference=reference))
    pd.concat(model_deltas, ignore_index=True).to_csv(
        OUTPUT / "paired_30_vs_cnn2d.csv", index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    colors = ("#8b4e83", "#aa6423", "#245889", "#14796e")
    for axis, metric in zip(axes, ("AP", "AUROC")):
        for (model, label), color in zip(LABELS.items(), colors):
            part = results[results.model == model]
            axis.plot(part.epoch, part[metric], "o-", label=label, color=color)
        axis.set(xlabel="Training epochs per fold", ylabel=f"Pooled out-of-fold {metric}",
                 xticks=EPOCHS, xlim=(1, 32))
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncols=2, fontsize=8)
    fig.savefig(OUTPUT / "learning_curves.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    run()
