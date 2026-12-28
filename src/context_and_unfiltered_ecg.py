"""Separate the effects of temporal context and beat-quality rejection."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
import yaml

from audit import KEYS, annotated_minutes
from context_length import paired_deltas
from evaluate import metrics
from experiments import spectral_network
from gpu_training_budget import DEVICE, run_model
from literature_filter import CACHE, to_spectrogram
from train import network

OUTPUT = Path("experiments/18_context_and_unfiltered_ecg")
ORIGINAL = Path("experiments/07_cnn2d_relative_edr_power/predictions.csv")
EPOCHS = (3,)


def candidates(data, radius):
    manifest = pd.read_csv("results/manifest.csv").query("included")
    rows = pd.concat(
        [annotated_minutes(data, record, radius) for record in manifest.record],
        ignore_index=True,
    )
    return rows.merge(
        manifest[["record", "group", "fold"]], on="record", validate="many_to_one"
    )[KEYS].sort_values(["record", "minute"]).reset_index(drop=True)


def original_windows(record, minutes, radius):
    signal = np.load(Path("cache") / f"{record}.npy")
    return np.stack([
        signal[:, (minute - radius) * 240 : (minute + radius + 1) * 240]
        for minute in minutes
    ])


def all_rr_windows(record, minutes, radius):
    with np.load(CACHE / f"{record}_beats.npz") as beats:
        times, rr, edr = (beats[key] for key in ("times", "rr", "edr"))
    starts = (minutes - radius) * 240
    timestamps = (starts[:, None] + np.arange((2 * radius + 1) * 240)) / 4
    return np.stack(
        [np.interp(timestamps, times, trace) for trace in (rr, edr)], axis=1
    ).astype(np.float32)


def spectral_features(rows, radius, windows):
    maps = []
    for record, part in rows.groupby("record", sort=False):
        series = windows(record, part.minute.to_numpy(dtype=int), radius)
        maps.append(to_spectrogram(torch.from_numpy(series)))
    return torch.cat(maps)


def raw_features(data, rows):
    samples_per_minute = 6000
    inputs = np.empty((len(rows), 1, samples_per_minute), dtype=np.float32)
    for record, part in rows.groupby("record", sort=False):
        ecg = wfdb.rdrecord(str(data / record), channels=[0], return_res=32).p_signal[:, 0]
        for index, minute in zip(part.index, part.minute.astype(int)):
            start = minute * samples_per_minute
            inputs[index, 0] = ecg[start : start + samples_per_minute]
    return torch.from_numpy(inputs)


def fit(name, features, rows, settings, build_model):
    labels = torch.tensor(rows.label.to_numpy(), device=DEVICE, dtype=torch.float32)
    run_model(
        name, features.to(DEVICE), labels, rows, settings, build_model,
        output=OUTPUT, epochs=EPOCHS,
    )
    return pd.read_csv(OUTPUT / name / "predictions.csv")


def write_summary(predictions, common, minutes_5, minutes_1):
    scores = []
    paired = []
    for name, rows in predictions.items():
        matched = rows.merge(common, on=KEYS, validate="one_to_one")
        paired.append(matched)
        native = minutes_1 if name == "raw_ecg_1min" else minutes_5
        scores.append(dict(model=name, scope="common", **metrics(matched)))
        scores.append(dict(
            model=name, scope="training_policy", **metrics(rows),
            candidate_minutes=len(native), candidate_coverage=len(rows) / len(native),
        ))
    pd.DataFrame(scores).to_csv(OUTPUT / "summary.csv", index=False)

    comparisons = (
        ("original_1min", "original_3min"),
        ("original_1min", "original_5min"),
        ("original_3min", "original_5min"),
        ("no_rr_rejection_5min_common", "original_5min"),
    )
    aligned = pd.concat(paired, ignore_index=True)
    results = []
    for candidate, reference in comparisons:
        delta = paired_deltas(
            aligned[aligned.model.isin([candidate, reference])],
            comparison="model", candidate=candidate, reference=reference,
        )
        results.append(delta.assign(candidate=candidate, reference=reference))
    pd.concat(results, ignore_index=True).to_csv(OUTPUT / "paired_difference.csv", index=False)


def run():
    settings = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))
    data = Path(settings["data"])
    minutes_5 = candidates(data, radius=2)
    minutes_1 = candidates(data, radius=0)
    common = minutes_5.merge(pd.read_csv(ORIGINAL)[KEYS], on=KEYS, validate="one_to_one")
    print(f"{torch.__version__} | {torch.cuda.get_device_name(DEVICE)}", flush=True)
    print(f"{len(common)} common targets; {len(minutes_5)} full 5-minute contexts", flush=True)

    predictions = {}
    for radius in (0, 1, 2):
        name = f"original_{2 * radius + 1}min"
        maps = spectral_features(common, radius, original_windows)
        predictions[name] = fit(name, maps, common, settings, spectral_network)

    for scope, rows in (("common", common), ("all", minutes_5)):
        name = f"no_rr_rejection_5min_{scope}"
        maps = spectral_features(rows, 2, all_rr_windows)
        predictions[name] = fit(name, maps, rows, settings, spectral_network)

    name = "raw_ecg_1min"
    features = raw_features(data, minutes_1)
    predictions[name] = fit(name, features, minutes_1, settings, network)
    write_summary(predictions, common, minutes_5, minutes_1)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()

