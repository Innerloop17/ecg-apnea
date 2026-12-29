"""Transfer Shannon and a matched STFT control to Dublin."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit import KEYS
from context_and_unfiltered_ecg import ORIGINAL
from context_length import paired_deltas
from dublin_transfer import OUTPUT as DUBLIN, dublin_windows, summarize
from experiments import spectral_network
from gpu_training_budget import DEVICE, context_windows, fit_fold
from literature_filter import to_spectrogram
from model_extensions import inputs
from operating_points import select_threshold
from time_frequency_comparison import cwt_map
from wavelet_sweep import wavelet_spectrum

OUTPUT = Path("experiments/22_shannon_dublin")


def external_windows(rows):
    return torch.from_numpy(np.concatenate([
        dublin_windows(record, part.minute.to_numpy(dtype=int), 2)
        for record, part in rows.groupby("record", sort=False)
    ]))


def maps(series, filters):
    if filters is None:
        return to_spectrogram(series).to(DEVICE)
    return torch.cat([cwt_map(batch.to(DEVICE), filters) for batch in series.split(32)])


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    settings, _ = inputs()
    source = pd.read_csv(ORIGINAL)[KEYS].sort_values(["record", "minute"]).reset_index(drop=True)
    candidates = pd.read_csv(DUBLIN / "candidates.csv").sort_values(["record", "minute"])
    eligible = candidates[candidates.rr_eligible]
    validation = np.flatnonzero(source.fold == 5)
    train = torch.tensor(np.flatnonzero(source.fold != 5), device=DEVICE)
    target_index = len(source) + np.arange(len(eligible))
    labels = torch.tensor(source.label.to_numpy(), device=DEVICE, dtype=torch.float32)
    source_windows = context_windows(source)
    target_windows = external_windows(eligible)
    predictions, fits = [], []
    for name in ("stft", "shannon"):
        print(f"{name}: 10 epochs on Apnea-ECG folds 1–4, then inference", flush=True)
        filters = wavelet_spectrum("shan1.0-1.0", DEVICE) if name == "shannon" else None
        features = torch.cat((maps(source_windows, filters), maps(target_windows, filters)))
        scores, timing = fit_fold(
            features, labels, train, np.r_[validation, target_index],
            settings, spectral_network, epochs=(10,),
        )
        del features
        validation_scores, test_scores = np.split(scores[10], [len(validation)])
        threshold, accuracy = select_threshold(source.label.iloc[validation], validation_scores)
        fits.append(dict(model=name, epoch=10, train_minutes=len(train),
                         validation_minutes=len(validation), source_threshold=threshold,
                         source_validation_balanced_accuracy=accuracy, fit_seconds=timing[-1]["fit_seconds"]))
        result = candidates.merge(
            eligible[["record", "minute"]].assign(probability=test_scores),
            on=["record", "minute"], how="left", validate="one_to_one",
        )
        predictions.append(result.assign(model=name, group=result.record, threshold=threshold,
                                         alert=result.probability.ge(threshold)))

    results = pd.concat(predictions, ignore_index=True)
    results.to_csv(OUTPUT / "predictions.csv", index=False)
    pd.DataFrame(fits).to_csv(OUTPUT / "fits.csv", index=False)
    scores, differences = [], []
    for overlap in (1, 10):
        labeled = results.assign(label=results.overlap.ge(overlap).astype(int))
        scores.extend(summarize(rows, overlap) for _, rows in labeled.groupby("model"))
        common = labeled.dropna(subset=["probability"]).assign(fold=0)
        differences.append(paired_deltas(common, "model", "shannon", "stft").assign(rule=overlap))
    summary = pd.DataFrame(scores)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    pd.concat(differences).to_csv(OUTPUT / "paired_difference.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()

