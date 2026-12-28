"""Summarize paired results and illustrate the maps and a held-out night."""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wfdb

from context_length import paired_deltas
from literature_filter import to_spectrogram
from time_frequency_comparison import OUTPUT, cwt_map, morlet_spectrum

COLORS = {"stft": "#245889", "cwt": "#b96526", "fusion": "#14796e"}
NAMES = {"stft": "STFT", "cwt": "Morlet CWT", "fusion": "STFT + CWT"}


def draw_maps():
    # The same five-minute excerpt shown in the previous EDR report.
    window = torch.from_numpy(np.load("cache/x01.npy")[:, 300 * 240 : 305 * 240])[None]
    stft = to_spectrogram(window)[0].numpy()
    cwt = cwt_map(window, morlet_spectrum(window.device))[0].numpy()
    maps = np.stack([stft, cwt], axis=1)
    maps -= maps.mean(axis=(2, 3), keepdims=True)
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5), sharex=True, sharey=True,
                            layout="constrained")
    for row, (content, signal) in enumerate(zip(maps, ("RR", "EDR"))):
        limit = np.percentile(np.abs(content), 98)
        for column, (ax, values, method) in enumerate(zip(axes[row], content, ("STFT", "CWT"))):
            image = ax.imshow(
                values, extent=(12, 284, 0.015625, 0.515625), origin="lower",
                aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-limit,
                vmax=limit,
            )
            ax.set(title=f"{signal} | {method}", xlim=(0, 300))
            if column == 0:
                ax.set_ylabel("Frequency (Hz)")
            if row == 1:
                ax.set_xlabel("Seconds within the window")
        fig.colorbar(image, ax=axes[row], label="Relative log power (dB)", shrink=0.85)
    fig.savefig(OUTPUT / "x01_maps.png", dpi=180, facecolor="white")
    plt.close(fig)


def draw_night(predictions):
    record = "x01"
    annotation = wfdb.rdann(str(Path("data") / record), "apn")
    minutes = annotation.sample // 6000
    positive = np.asarray(annotation.symbol) == "A"
    edges = np.r_[minutes, minutes[-1] + 1] / 60
    fig, (reference, scores) = plt.subplots(
        2, 1, figsize=(9, 3.4), sharex=True, height_ratios=(1, 4), layout="constrained"
    )
    reference.stairs(positive.astype(int), edges, baseline=0, fill=True, color="#c77e69")
    reference.set(yticks=[0, 1], yticklabels=["N", "A"], ylim=(-0.1, 1.15),
                  title="x01: reference and held-out predictions")
    night = predictions[predictions.record == record]
    for model, part in night.groupby("model", sort=False):
        values = part.set_index("minute").probability.reindex(minutes)
        scores.plot((minutes + 0.5) / 60, values, label=NAMES[model], color=COLORS[model],
                    linewidth=1.05, alpha=0.9)
    scores.set(xlabel="Hours from recording start", ylabel="Model score", ylim=(-0.02, 1.02))
    handles, labels = scores.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncols=3, fontsize=8)
    scores.grid(axis="y", alpha=0.2)
    for ax in (reference, scores):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT / "x01_night_predictions.png", dpi=180, facecolor="white")
    plt.close(fig)


def run():
    pooled, all_predictions = [], []
    for model, name in NAMES.items():
        folder = OUTPUT / model
        scores = pd.read_csv(folder / "metrics.csv")
        pooled.append(scores[scores.fold == "pooled"].assign(representation=name))
        all_predictions.append(pd.read_csv(folder / "predictions.csv"))
    results = pd.concat(pooled, ignore_index=True)
    results[["representation", "epoch", "minutes", "AP", "AUROC"]].to_csv(
        OUTPUT / "summary.csv", index=False
    )
    predictions = pd.concat(all_predictions, ignore_index=True)
    intervals = []
    for reference, candidate in combinations(NAMES, 2):
        pair = predictions[predictions.model.isin((reference, candidate))]
        deltas = paired_deltas(pair, "model", candidate, reference)
        intervals.append(deltas.assign(candidate=candidate, reference=reference))
    pd.concat(intervals, ignore_index=True).to_csv(OUTPUT / "paired_difference.csv", index=False)
    draw_maps()
    draw_night(predictions)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    torch.set_num_threads(4)
    run()
