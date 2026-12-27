"""Train a small Vision Transformer on the same maps as experiment 07."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from literature_filter import to_spectrogram
from model_extensions import inputs, save_scores
from train import predict_cnn

OUTPUT = Path("experiments/11_vit_rr_relative_edr")


class SpectralViT(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.patch = nn.Conv2d(channels, 32, (4, 2), stride=(4, 2))
        self.position = nn.Parameter(torch.zeros(1, 68, 32))
        nn.init.normal_(self.position, std=0.02)
        block = nn.TransformerEncoderLayer(
            32, 4, dim_feedforward=64, dropout=0, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.head = nn.Linear(32, 1)

    def forward(self, maps):
        patches = self.patch(maps).flatten(2).transpose(1, 2)
        tokens = self.encoder(patches + self.position)
        return self.head(tokens.mean(dim=1)).squeeze(-1)


def run():
    settings, baseline = inputs()
    windows = []
    for record, part in baseline.groupby("record", sort=False):
        signal = np.load(f"cache/{record}.npy")
        windows.extend(
            signal[:, (minute - 2) * 240 : (minute + 3) * 240] for minute in part.minute
        )
    maps = to_spectrogram(torch.from_numpy(np.stack(windows)))
    labels = torch.tensor(baseline.label.to_numpy(), dtype=torch.float32)
    rows = baseline.assign(model="Spectral-ViT", probability=np.nan)
    for fold in sorted(rows.fold.unique()):
        train = np.flatnonzero(rows.fold != fold)
        test = np.flatnonzero(rows.fold == fold)
        rows.loc[test, "probability"] = predict_cnn(
            maps, labels, train, test, settings, SpectralViT
        )
        print(f"Finished ViT fold {int(fold)}", flush=True)
    save_scores(OUTPUT, baseline, rows)


if __name__ == "__main__":
    torch.set_num_threads(4)
    print(torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU", flush=True)
    run()
