"""Compare fixed training budgets on one GPU with the original grouped folds."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from evaluate import metrics
from experiments import spectral_network
from literature_filter import to_spectrogram
from model_extensions import inputs
from spectral_vit import SpectralViT
from train import network

OUTPUT = Path("experiments/13_gpu_training_budget")
EPOCHS = (3, 10, 30)
DEVICE = torch.device("cuda")


def fit_fold(features, labels, train, test, settings, build_model, epochs=EPOCHS, checkpoint=None):
    torch.manual_seed(settings["seed"])
    model = build_model(features.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    training = features[train]
    axes = (0, *range(2, training.ndim))
    mean = training.mean(dim=axes, keepdim=True)
    scale = training.std(dim=axes, keepdim=True).clamp_min(1e-6)
    train_features = (training - mean) / scale
    train_labels = labels[train]
    test_features = (features[test] - mean) / scale
    batch_size = settings["batch_size"]
    scores, timings = {}, []
    elapsed_fit = 0.0

    for epoch in range(1, epochs[-1] + 1):
        model.train()
        order = torch.randperm(len(train), device=DEVICE)
        torch.cuda.synchronize()
        start = perf_counter()
        loss_sum = torch.zeros((), device=DEVICE)
        for batch in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_features[batch])
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, train_labels[batch]
            )
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(batch)
        torch.cuda.synchronize()
        elapsed_fit += perf_counter() - start
        timings.append(dict(
            epoch=epoch, train_loss=loss_sum.item() / len(train),
            fit_seconds=elapsed_fit,
        ))

        if epoch in epochs:
            model.eval()
            with torch.inference_mode():
                scores[epoch] = torch.cat([
                    model(batch).sigmoid() for batch in test_features.split(batch_size)
                ]).cpu().numpy()
    if checkpoint is not None:
        torch.save(dict(state={name: value.cpu() for name, value in model.state_dict().items()},
                        mean=mean.cpu(), scale=scale.cpu()), checkpoint)
    return scores, timings


def run_model(
    name, features, labels, cohort, settings, build_model, *, output=OUTPUT, epochs=EPOCHS
):
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    predictions, training = [], []
    for fold in sorted(cohort.fold.unique()):
        train = torch.tensor(np.flatnonzero(cohort.fold != fold), device=DEVICE)
        test = np.flatnonzero(cohort.fold == fold)
        scores, timings = fit_fold(features, labels, train, test, settings, build_model, epochs)
        for epoch, probability in scores.items():
            predictions.append(
                cohort.iloc[test].assign(model=name, epoch=epoch, probability=probability)
            )
        training.extend(dict(fold=int(fold), **row) for row in timings)
        print(f"{name}, fold {int(fold)}: {timings[-1]['fit_seconds']:.1f} s", flush=True)

    rows = pd.concat(predictions, ignore_index=True)
    rows.to_csv(folder / "predictions.csv", index=False)
    pd.DataFrame(training).to_csv(folder / "training.csv", index=False)
    scores = []
    for epoch, part in rows.groupby("epoch"):
        scores.extend(
            dict(epoch=epoch, fold=int(fold), **metrics(held_out))
            for fold, held_out in part.groupby("fold")
        )
        scores.append(dict(epoch=epoch, fold="pooled", **metrics(part)))
    pd.DataFrame(scores).to_csv(folder / "metrics.csv", index=False)


def context_windows(cohort, cache=Path("cache")):
    windows = []
    for record, part in cohort.groupby("record", sort=False):
        signal = np.load(cache / f"{record}.npy")
        windows.extend(
            signal[:, (minute - 2) * 240 : (minute + 3) * 240] for minute in part.minute
        )
    return torch.from_numpy(np.stack(windows))


def run():
    print(f"{torch.__version__} | {torch.cuda.get_device_name(DEVICE)}", flush=True)
    settings, baseline = inputs()
    cohort = baseline[["record", "minute", "group", "fold", "label"]]
    series = context_windows(cohort)
    maps = to_spectrogram(series).to(DEVICE)
    signals = series.to(DEVICE)
    labels = torch.tensor(cohort.label.to_numpy(), dtype=torch.float32, device=DEVICE)
    models = (
        ("cnn1d_rr_edr", signals, network),
        ("cnn1d_rr", signals[:, :1], network),
        ("cnn2d_relative_edr", maps, spectral_network),
        ("spectral_vit", maps, SpectralViT),
    )
    for name, features, build_model in models:
        run_model(name, features, labels, cohort, settings, build_model)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
