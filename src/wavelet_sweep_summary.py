"""Rank every wavelet against the frozen STFT reference and draw the map examples."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from context_length import paired_deltas
from time_frequency_comparison import cwt_map, morlet_spectrum
from wavelet_sweep import OUTPUT, REUSED_MORLET, SHANNON_ALIAS, WAVELETS, wavelet_spectrum

PREVIOUS = Path("experiments/14_stft_cwt_fusion")


def result_folder(name):
    if name == "stft":
        return PREVIOUS / "stft"
    if name == REUSED_MORLET:
        return PREVIOUS / "cwt"
    if name == SHANNON_ALIAS:
        return OUTPUT / "shan1.0-1.0"
    return OUTPUT / name


def rank():
    rows = []
    for name in ("stft", *WAVELETS):
        metrics = pd.read_csv(result_folder(name) / "metrics.csv")
        scores = metrics[metrics.fold == "pooled"].iloc[0].to_dict()
        rows.append(dict(wavelet=name, source=result_folder(name).as_posix(), **scores))
    results = pd.DataFrame(rows).drop(columns="fold")
    return results.sort_values("AP", ascending=False, kind="stable")


def draw_ranking(results, baseline):
    display = results[results.wavelet != "stft"].reset_index(drop=True)
    colors = [
        "#8293a0" if name == SHANNON_ALIAS else "#296c87" for name in display.wavelet
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 8), sharey=True, layout="constrained")
    y = np.arange(len(display))
    for ax, metric in zip(axes, ("AP", "AUROC")):
        ax.axvline(baseline[metric], color="#ac513d", ls="--", label="STFT reference")
        ax.scatter(display[metric], y, color=colors, s=28)
        ax.set(xlabel=f"Pooled out-of-fold {metric}", yticks=y, yticklabels=display.wavelet)
        ax.grid(axis="y", alpha=0.17)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", fontsize=9)
    fig.savefig(OUTPUT / "wavelet_ranking.png", dpi=180, facecolor="white")
    plt.close(fig)


def draw_maps(candidate):
    excerpt = torch.from_numpy(np.load("cache/x01.npy")[:, 300 * 240 : 305 * 240])[None]
    device = excerpt.device
    names = (REUSED_MORLET, candidate)
    filters = (morlet_spectrum(device), wavelet_spectrum(candidate, device))
    maps = np.stack([cwt_map(excerpt, bank)[0].numpy() for bank in filters], axis=1)
    maps -= maps.mean(axis=(2, 3), keepdims=True)

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5), sharex=True, sharey=True,
                            layout="constrained")
    for row, signal in enumerate(("RR", "EDR")):
        limit = np.percentile(np.abs(maps[row]), 98)
        for column, name in enumerate(names):
            ax = axes[row, column]
            image = ax.imshow(
                maps[row, column], extent=(12, 284, 0.015625, 0.515625),
                origin="lower", aspect="auto", interpolation="nearest", cmap="RdBu_r",
                vmin=-limit, vmax=limit,
            )
            ax.set(title=f"{signal} | {name}", xlim=(0, 300))
            if column == 0:
                ax.set_ylabel("Frequency (Hz)")
            if row == 1:
                ax.set_xlabel("Seconds within the window")
        fig.colorbar(image, ax=axes[row], label="Relative log power (dB)", shrink=0.85)
    fig.savefig(OUTPUT / "x01_wavelet_maps.png", dpi=180, facecolor="white")
    plt.close(fig)


def run():
    results = rank()
    results.to_csv(OUTPUT / "summary.csv", index=False)
    reference = "stft"
    baseline = results.set_index("wavelet").loc[reference]
    finalists = results[~results.wavelet.isin((reference, SHANNON_ALIAS))]
    candidates = list(dict.fromkeys([*finalists.wavelet.head(3), REUSED_MORLET]))
    comparisons = []
    for candidate in candidates:
        pair = pd.concat([
            pd.read_csv(result_folder(name) / "predictions.csv").assign(variant=name)
            for name in (reference, candidate)
        ])
        deltas = paired_deltas(pair, "variant", candidate, reference)
        comparisons.append(deltas.assign(candidate=candidate, reference=reference))
    pd.concat(comparisons, ignore_index=True).to_csv(
        OUTPUT / "paired_top_vs_stft.csv", index=False
    )
    draw_ranking(results, baseline)
    best_new = finalists[finalists.wavelet != REUSED_MORLET].iloc[0].wavelet
    draw_maps(best_new)
    print(results[["wavelet", "AP", "AUROC"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    torch.set_num_threads(4)
    run()
