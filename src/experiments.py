"""Run the CNN extensions against the original out-of-fold predictions."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from evaluate import metrics
from train import predict_cnn, network

ROOT = Path("experiments")
NAMES = [
    "01_lightgbm_features",
    "02_cnn1d_rr_edr",
    "03_cnn1d_rr",
    "04_cnn2d_spectrogram",
    "05_cnn2d_rr",
]
MODELS = ["LightGBM", "CNN", "CNN-RR", "CNN-STFT", "CNN-STFT-RR"]


def spectral_map(windows: torch.Tensor) -> torch.Tensor:
    # Each Hann frame spans 32 seconds and advances by 8 seconds at 4 Hz.
    frames = windows.unfold(-1, 128, 32)
    frames = frames - frames.mean(dim=-1, keepdim=True)
    taper = torch.hann_window(128)
    spectrum = torch.fft.rfft(frames * taper)
    power = spectrum.abs().square() * (2 / (4 * taper.square().sum()))
    log_power = 10 * torch.log10(power[..., 1:17].clamp_min(1e-10))
    return log_power.transpose(-1, -2).contiguous()


def spectral_network(channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, 8, 3, padding=1),
        nn.ReLU(),
        nn.AvgPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 1),
        nn.Flatten(start_dim=0),
    )


def save_experiment(index: int, rows: pd.DataFrame) -> None:
    folder = ROOT / NAMES[index]
    folder.mkdir(parents=True, exist_ok=True)
    rows.to_csv(folder / "predictions.csv", index=False)
    scores = [
        dict(fold=int(fold), **metrics(part)) for fold, part in rows.groupby("fold")
    ]
    overall = metrics(rows)
    pd.DataFrame(scores + [dict(fold="pooled", **overall)]).to_csv(
        folder / "metrics.csv", index=False
    )


def run(rr2d_only: bool = False) -> None:
    settings = yaml.safe_load(
        Path("configs/study.yaml").read_text(encoding="utf-8-sig")
    )
    baseline = pd.read_csv("results/predictions.csv")
    if not rr2d_only:
        for index in (0, 1):
            save_experiment(index, baseline[baseline.model == MODELS[index]])
    rows = (
        baseline[baseline.model == "CNN"]
        .sort_values(["record", "minute"])
        .reset_index(drop=True)
    )
    windows = []
    for record, part in rows.groupby("record", sort=False):
        signals = np.load(f"cache/{record}.npy")
        for minute in part.minute:
            windows.append(signals[:, (minute - 2) * 240 : (minute + 3) * 240])
    series = torch.from_numpy(np.stack(windows))
    labels = torch.tensor(rows.label.to_numpy(), dtype=torch.float32)
    extensions = [4] if rr2d_only else [2, 3, 4]
    for index in extensions:
        if index == 2:
            inputs = series[:, :1]
            model = network
        else:
            channels = series[:, :1] if index == 4 else series
            inputs = torch.cat([spectral_map(batch) for batch in channels.split(128)])
            model = spectral_network
        predictions = rows.copy()
        predictions["model"] = MODELS[index]
        for fold in sorted(rows.fold.unique()):
            test = np.flatnonzero(rows.fold == fold)
            train = np.flatnonzero(rows.fold != fold)
            predictions.loc[test, "probability"] = predict_cnn(
                inputs, labels, train, test, settings, model
            )
            print(NAMES[index], "fold", int(fold), flush=True)
        save_experiment(index, predictions)


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--rr2d-only", action="store_true")
    run(parser.parse_args().rr2d_only)
