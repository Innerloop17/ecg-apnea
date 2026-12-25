from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from preprocess import prepare


def network(channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(channels, 12, 15, stride=4),
        nn.ReLU(),
        nn.AvgPool1d(4),
        nn.Conv1d(12, 16, 7),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(16, 1),
        nn.Flatten(start_dim=0),
    )


def predict_cnn(windows, labels, train, test, settings, build_model=network):
    torch.manual_seed(settings["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(windows.shape[1]).to(device)
    training = windows[train]
    axes = (0, *range(2, training.ndim))
    mean = training.mean(dim=axes, keepdim=True)
    scale = training.std(dim=axes, keepdim=True).clamp_min(1e-6)
    batches = DataLoader(
        TensorDataset(training, labels[train]), settings["batch_size"], shuffle=True
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(settings["epochs"]):
        for inputs, target in batches:
            logits = model(((inputs - mean) / scale).to(device))
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, target.to(device)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        scores = [
            model(((batch - mean) / scale).to(device)).sigmoid().cpu()
            for batch in windows[test].split(settings["batch_size"])
        ]
    return torch.cat(scores).numpy()


def run() -> None:
    settings = yaml.safe_load(
        Path("configs/study.yaml").read_text(encoding="utf-8-sig")
    )
    folder = Path(settings["data"])
    output = Path("results")
    output.mkdir(exist_ok=True)
    groups = {
        r: group.split()[0] for group in settings["groups"] for r in group.split()
    }
    duplicates = {"c06": "c05", "x35": "x22"}
    frames, windows = [], []
    for record in sorted(groups.keys() - duplicates.keys()):
        frame = prepare(folder, record)
        frames.append(frame)
        channels = np.load(f"cache/{record}.npy")
        for minute in frame.minute:
            windows.append(channels[:, (minute - 2) * 240 : (minute + 3) * 240])
    data = pd.concat(frames, ignore_index=True)
    data["group"] = data.record.map(groups)
    signals = torch.from_numpy(np.stack(windows))
    labels = torch.tensor(data.label.to_numpy(), dtype=torch.float32)
    features = data[["median_rr", "sd_rr", "rmssd", "sd_edr"]]
    split = StratifiedGroupKFold(5, shuffle=True, random_state=settings["seed"])
    predictions = []
    for fold, (train, test) in enumerate(
        split.split(features, data.label, data.group), 1
    ):
        data.loc[test, "fold"] = fold
        baseline = LGBMClassifier(
            n_estimators=100, num_leaves=15, random_state=settings["seed"], verbosity=-1
        )
        baseline.fit(features.iloc[train], data.label.iloc[train])
        scores = {
            "LightGBM": baseline.predict_proba(features.iloc[test])[:, 1],
            "CNN": predict_cnn(signals, labels, train, test, settings),
        }
        for name, probability in scores.items():
            rows = data.iloc[test][
                ["record", "minute", "group", "fold", "label"]
            ].copy()
            predictions.append(rows.assign(model=name, probability=probability))
        print("Finished fold", fold, flush=True)
    pd.concat(predictions).to_csv(output / "predictions.csv", index=False)
    manifest = pd.DataFrame({"group": groups}).rename_axis("record")
    manifest["duplicate_of"] = pd.Series(duplicates)
    manifest["included"] = manifest.duplicate_of.isna()
    manifest["fold"] = manifest.group.map(data.groupby("group").fold.first())
    counts = pd.crosstab(data.record, data.label).rename(
        columns={0: "normal", 1: "apnea"}
    )
    manifest.join(counts).fillna({"normal": 0, "apnea": 0}).to_csv(
        output / "manifest.csv"
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
