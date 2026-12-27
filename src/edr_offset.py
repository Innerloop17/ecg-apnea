"""Test EDR offset in 1D or EDR log-power level in 2D, leaving RR unchanged."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from evaluate import metrics
from experiments import ROOT, NAMES, spectral_map, spectral_network
from train import network, predict_cnn


def run(spectral: bool = False) -> None:
    settings = yaml.safe_load(
        Path("configs/study.yaml").read_text(encoding="utf-8-sig")
    )
    rows = pd.read_csv(ROOT / NAMES[1] / "predictions.csv")
    rows = rows.sort_values(["record", "minute"]).reset_index(drop=True)
    windows = []
    levels = []
    for record, part in rows.groupby("record", sort=False):
        signal = np.load(f"cache/{record}.npy")
        for minute in part.minute:
            window = signal[:, (minute - 2) * 240 : (minute + 3) * 240].copy()
            if not spectral:
                level = window[1].mean()
                levels.append(level)
                window[1] -= level
            windows.append(window)
    inputs = torch.from_numpy(np.stack(windows))
    labels = torch.tensor(rows.label.to_numpy(), dtype=torch.float32)
    if spectral:
        inputs = torch.cat([spectral_map(batch) for batch in inputs.split(128)])
        edr = inputs[:, 1]
        # Keep spectral contrasts but discard the EDR map's overall power level.
        edr -= edr.mean(dim=(1, 2), keepdim=True)
        model = spectral_network
        folder = ROOT / "07_cnn2d_relative_edr_power"
        rows["model"] = "CNN-relative-EDR-power"
    else:
        model = network
        folder = ROOT / "06_cnn1d_centered_edr"
        rows["model"] = "CNN-EDR-centered"
    for fold in sorted(rows.fold.unique()):
        train = np.flatnonzero(rows.fold != fold)
        test = np.flatnonzero(rows.fold == fold)
        rows.loc[test, "probability"] = predict_cnn(
            inputs, labels, train, test, settings, model
        )
    folder.mkdir(exist_ok=True)
    rows.to_csv(folder / "predictions.csv", index=False)
    scores = [
        dict(fold=int(fold), **metrics(part)) for fold, part in rows.groupby("fold")
    ]
    pd.DataFrame(scores + [dict(fold="pooled", **metrics(rows))]).to_csv(
        folder / "metrics.csv", index=False
    )
    if not spectral:
        rows.assign(mean_edr=levels).groupby("record").mean_edr.median().to_csv(
            folder / "night_levels.csv"
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--spectral", action="store_true")
    run(parser.parse_args().spectral)
