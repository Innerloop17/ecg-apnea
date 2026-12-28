"""Factorial test of context and ECG bandpass on the same target minutes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
import torch
from torch import nn
import wfdb
import yaml
from sklearn.metrics import roc_curve

from context_and_unfiltered_ecg import candidates
from context_length import paired_deltas
from evaluate import metrics
from gpu_training_budget import DEVICE

OUTPUT = Path("experiments/19_raw_ecg_factorial")
CHECKPOINTS = Path("cache/raw_ecg_factorial")
SAMPLES = 6000
EPOCHS = 3
BATCH_SIZE = 64


class WaveformCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, 25, stride=10, padding=12), nn.GELU(),
            nn.Conv1d(16, 24, 9, stride=5, padding=4), nn.GELU(),
            nn.Conv1d(24, 32, 7, dilation=2, padding=6), nn.GELU(),
            nn.Conv1d(32, 32, 7, dilation=8, padding=24), nn.GELU(),
        )
        self.head = nn.Linear(96, 1)

    def forward(self, ecg):
        encoded = self.encoder(ecg.unsqueeze(1))
        middle = encoded.shape[-1] // 2
        center = encoded[:, :, middle - 60 : middle + 60]
        pooled = torch.cat((center.mean(-1), center.amax(-1), encoded.mean(-1)), dim=1)
        return self.head(pooled).squeeze(1)


def waveforms(data, rows):
    recordings, centers = [], []
    offset = 0
    for record, part in rows.groupby("record", sort=False):
        ecg = wfdb.rdrecord(str(data / record), channels=[0], return_res=32).p_signal[:, 0]
        complete = len(ecg) // SAMPLES
        recordings.append(ecg[: complete * SAMPLES].reshape(complete, SAMPLES))
        centers.extend(offset + part.minute.astype(int))
        offset += complete
    return np.concatenate(recordings), np.asarray(centers)


def fit(samples, centers, rows, radius, seed, destination=None):
    moments = samples.mean(dim=1)
    second_moments = samples.square().mean(dim=1)
    minutes = torch.arange(-radius, radius + 1, device=DEVICE)
    labels = torch.tensor(rows.label.to_numpy(), device=DEVICE, dtype=torch.float32)
    centers = torch.tensor(centers, device=DEVICE)
    logits = np.empty(len(rows))
    folds = sorted(rows.fold.unique())
    for fold in folds if destination is None else folds[-1:]:
        torch.manual_seed(seed)
        train = torch.tensor(np.flatnonzero(rows.fold != fold), device=DEVICE)
        test = torch.tensor(np.flatnonzero(rows.fold == fold), device=DEVICE)
        training_centers = centers[train]
        mean = moments[training_centers].mean()
        scale = (second_moments[training_centers].mean() - mean.square()).sqrt().clamp_min(1e-6)
        model = WaveformCNN().to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        for _ in range(EPOCHS):
            model.train()
            for batch in train[torch.randperm(len(train), device=DEVICE)].split(BATCH_SIZE):
                windows = samples[centers[batch, None] + minutes].flatten(1)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    model((windows - mean) / scale), labels[batch]
                )
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            for batch in test.split(BATCH_SIZE):
                windows = samples[centers[batch, None] + minutes].flatten(1)
                logits[batch.cpu().numpy()] = model((windows - mean) / scale).sigmoid().cpu().numpy()
        if destination is not None:
            validation = test.cpu().numpy()
            fpr, tpr, thresholds = roc_curve(rows.label.to_numpy()[validation], logits[validation])
            torch.save(dict(
                state={key: value.cpu() for key, value in model.state_dict().items()},
                mean=mean.cpu(), scale=scale.cpu(), radius=radius,
                threshold=float(thresholds[np.argmax(tpr - fpr)]),
            ), destination)
        print(f"{2 * radius + 1} min Â· fold {int(fold)} complete", flush=True)
    if destination is None:
        return rows.assign(probability=logits)


def run(resume=False):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    settings = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))
    data = Path(settings["data"])
    rows = candidates(data, radius=2)
    raw, centers = waveforms(data, rows)
    bandpass = butter(3, (0.5, 40), fs=100, btype="bandpass", output="sos")
    results = []
    for policy in ("raw", "bandpass"):
        print(policy, flush=True)
        if policy == "bandpass":
            for start in range(0, len(raw), 128):
                raw[start : start + 128] = sosfiltfilt(bandpass, raw[start : start + 128], axis=1)
        samples = torch.from_numpy(raw).to(DEVICE)
        for radius in (0, 2):
            name = f"{policy}_{2 * radius + 1}min"
            output = OUTPUT / f"{name}.csv"
            checkpoint = CHECKPOINTS / f"{name}.pt"
            if not resume or not output.exists():
                result = fit(samples, centers, rows, radius, settings["seed"]).assign(model=name)
                result.to_csv(output, index=False)
            results.append(pd.read_csv(output))
            if not resume or not checkpoint.exists():
                fit(samples, centers, rows, radius, settings["seed"], checkpoint)
        del samples
    predictions = pd.concat(results, ignore_index=True)
    pd.DataFrame([dict(model=name, **metrics(part)) for name, part in predictions.groupby("model")]).to_csv(
        OUTPUT / "summary.csv", index=False
    )
    pairs = [("raw_5min", "raw_1min"), ("bandpass_1min", "raw_1min"),
             ("bandpass_5min", "raw_5min"), ("bandpass_5min", "bandpass_1min")]
    pd.concat([
        paired_deltas(predictions[predictions.model.isin([left, right])], "model", left, right)
        .assign(candidate=left, reference=right) for left, right in pairs
    ], ignore_index=True).to_csv(OUTPUT / "paired_difference.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse saved outputs from the same settings.")
    run(resume=parser.parse_args().resume)

