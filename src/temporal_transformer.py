"""Grouped validation of temporal attention on the original RR/EDR maps."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml
from sklearn.metrics import average_precision_score, roc_curve

from audit import KEYS
from context_length import paired_deltas
from evaluate import metrics
from experiments import spectral_network
from gpu_training_budget import DEVICE
from context_and_unfiltered_ecg import ORIGINAL, original_windows, spectral_features

OUTPUT = Path("experiments/20_temporal_transformer")
CHECKPOINTS = Path("cache/temporal_transformer")
BUDGET = (3, 6)
CANDIDATES = {
    "compact": (32, 2, 2, 0.1, 0.001),
    "framewise": (32, 2, 1, 0.1, 0.001),
    "wider": (64, 2, 2, 0.1, 0.0005),
    "regularized": (32, 3, 2, 0.2, 0.0005),
    "long_patch": (48, 2, 3, 0.1, 0.0005),
}


class TemporalTransformer(nn.Module):
    def __init__(self, config, local=False):
        super().__init__()
        width, depth, frames, dropout, _ = config
        self.patch = nn.Conv2d(2, width, (16, frames), stride=(16, frames))
        count = (34 + frames - 1) // frames
        self.position = nn.Parameter(torch.empty(1, count, width))
        nn.init.normal_(self.position, std=0.02)
        block = nn.TransformerEncoderLayer(
            width, 4, dim_feedforward=width * 2, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 1))
        self.frames = frames
        self.local = local

    def forward(self, maps):
        padding = self.frames - 1
        if padding:
            maps = nn.functional.pad(maps, (0, (-maps.shape[-1]) % self.frames))
        tokens = self.patch(maps).squeeze(2).transpose(1, 2)
        tokens = tokens + self.position
        mask = None
        if self.local:
            time = torch.arange(tokens.shape[1], device=tokens.device)
            mask = (time[:, None] - time).abs() > 1
        tokens = self.encoder(tokens, mask=mask)
        return self.head(torch.cat((tokens[:, tokens.shape[1] // 2], tokens.mean(1)), dim=1)).squeeze(1)


def build_model(name, local=False):
    return spectral_network(2) if name == "cnn2d" else TemporalTransformer(CANDIDATES[name], local)


@torch.inference_mode()
def predict(model, maps):
    model.eval()
    return torch.cat([model(batch).sigmoid() for batch in maps.split(256)]).cpu().numpy()


def search(name, train, targets, validation, truth, seed, local=False):
    torch.manual_seed(seed)
    model = build_model(name, local).to(DEVICE)
    rate = 0.001 if name == "cnn2d" else CANDIDATES[name][-1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    trials = []
    best = None
    for epoch in range(1, BUDGET[-1] + 1):
        model.train()
        for batch in torch.randperm(len(train), device=DEVICE).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(train[batch]), targets[batch]
            )
            loss.backward()
            optimizer.step()
        if epoch in BUDGET:
            probability = predict(model, validation)
            ap = float(average_precision_score(truth, probability))
            trials.append(dict(config=name, local=local, epoch=epoch, validation_AP=ap))
            if best is None or ap > best["validation_AP"]:
                best = dict(
                    **trials[-1], probability=probability,
                    state={key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                )
    return best, trials


def select_models(maps, cohort, fit, validate, seed):
    training = maps[fit]
    mean = training.mean(dim=(0, 2, 3), keepdim=True)
    scale = training.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    training = (training - mean) / scale
    validation = (maps[validate] - mean) / scale
    targets = torch.tensor(cohort.label.to_numpy()[fit], device=DEVICE, dtype=torch.float32)
    truth = cohort.label.to_numpy()[validate]

    selected, trials = {}, []
    for name in ("cnn2d", *CANDIDATES):
        best, history = search(name, training, targets, validation, truth, seed)
        trials.extend(history)
        print(f"{name}: validation AP {best['validation_AP']:.4f} at epoch {best['epoch']}", flush=True)
        if name == "cnn2d":
            selected["cnn2d"] = best
        elif "global" not in selected or best["validation_AP"] > selected["global"]["validation_AP"]:
            selected["global"] = best

    local, history = search(selected["global"]["config"], training, targets, validation, truth, seed, local=True)
    selected["local"] = local
    trials.extend(history)
    for best in selected.values():
        fpr, tpr, thresholds = roc_curve(truth, best["probability"])
        best["threshold"] = float(thresholds[np.argmax(tpr - fpr)])
        best["mean"] = mean.cpu()
        best["scale"] = scale.cpu()
    return selected, trials


def frozen_predictions(checkpoint, maps):
    model = build_model(checkpoint["config"], checkpoint["local"]).to(DEVICE)
    model.load_state_dict(checkpoint["state"])
    return predict(model, (maps - checkpoint["mean"].to(DEVICE)) / checkpoint["scale"].to(DEVICE))


def run(resume=False):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    seed = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))["seed"]
    cohort = pd.read_csv(ORIGINAL)[KEYS].sort_values(["record", "minute"]).reset_index(drop=True)
    maps = spectral_features(cohort, 2, original_windows).to(DEVICE)
    folds = sorted(cohort.fold.unique())
    predictions, decisions, sweep = [], [], []
    for fold in [*folds, "dublin"]:
        saved = CHECKPOINTS / f"fold_{fold}.csv"
        trial_file = CHECKPOINTS / f"trials_{fold}.csv"
        selections = CHECKPOINTS / f"selected_{fold}.csv"
        if resume and saved.exists() and trial_file.exists() and selections.exists():
            predictions.append(pd.read_csv(saved))
            sweep.extend(pd.read_csv(trial_file).to_dict("records"))
            decisions.extend(pd.read_csv(selections).to_dict("records"))
            continue
        print(f"\nEvaluation: {fold}", flush=True)
        validation_fold = folds[-1] if fold == "dublin" else folds[(folds.index(fold) + 1) % len(folds)]
        train = np.flatnonzero(~cohort.fold.isin([fold, validation_fold]))
        validation = np.flatnonzero(cohort.fold == validation_fold)
        selected, trials = select_models(maps, cohort, train, validation, seed)
        sweep.extend(dict(test_fold=fold, validation_fold=validation_fold, **row) for row in trials)
        for family, checkpoint in selected.items():
            decisions.append(dict(
                test_fold=fold, validation_fold=validation_fold, model=family,
                **{key: checkpoint[key] for key in ("config", "epoch", "validation_AP", "threshold")},
            ))
            if fold == "dublin":
                torch.save({key: value for key, value in checkpoint.items() if key != "probability"},
                           CHECKPOINTS / f"{family}.pt")
            else:
                test = np.flatnonzero(cohort.fold == fold)
                probability = frozen_predictions(checkpoint, maps[test])
                predictions.append(cohort.iloc[test].assign(model=family, probability=probability))
        if fold != "dublin":
            pd.concat(predictions[-3:]).to_csv(saved, index=False)
            pd.DataFrame(sweep[-len(trials):]).to_csv(trial_file, index=False)
            pd.DataFrame(decisions[-3:]).to_csv(selections, index=False)
        pd.DataFrame(sweep).to_csv(OUTPUT / "validation_trials.csv", index=False)
        pd.DataFrame(decisions).to_csv(OUTPUT / "selected.csv", index=False)
    rows = pd.concat(predictions, ignore_index=True)
    rows.to_csv(OUTPUT / "predictions.csv", index=False)
    pd.DataFrame([dict(model=name, **metrics(part)) for name, part in rows.groupby("model")]).to_csv(
        OUTPUT / "summary.csv", index=False
    )
    pd.concat([
        paired_deltas(rows[rows.model.isin(("global", reference))],
                      comparison="model", candidate="global", reference=reference).assign(reference=reference)
        for reference in ("cnn2d", "local")
    ], ignore_index=True).to_csv(OUTPUT / "paired_difference.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse saved folds from the same settings.")
    run(resume=parser.parse_args().resume)

