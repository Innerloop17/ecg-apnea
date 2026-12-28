"""Evaluate validation-selected decision thresholds and account for abstentions."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from experiments import spectral_network
from gpu_training_budget import DEVICE, context_windows, fit_fold
from literature_filter import CACHE, to_spectrogram
from model_extensions import inputs
from preprocess import window_features
from time_frequency_comparison import cwt_map
from train import network
from wavelet_sweep import wavelet_spectrum

OUTPUT = Path("experiments/16_operating_points")
KEYS = ["record", "minute", "label"]
EPOCHS = 10
MODELS = {
    "lightgbm": "LightGBM",
    "cnn1d_rr": "1D CNN · RR",
    "cnn1d_rr_edr": "1D CNN · RR + EDR",
    "stft": "2D CNN · STFT",
    "shannon": "2D CNN · Shannon",
    "stft_strict": "2D CNN · STFT + stricter RR",
}


def candidates():
    coverage = pd.read_csv("experiments/09_filter_sensitivity/coverage.csv")
    eligible = (
        coverage[coverage.policy.isin(("original", "local20_gap3"))]
        .pivot(index=KEYS, columns="policy", values="retained")
        .reset_index()
        .rename(columns={"local20_gap3": "strict"})
    )
    manifest = pd.read_csv("results/manifest.csv")
    return eligible.merge(
        manifest.loc[manifest.included, ["record", "group", "fold"]],
        on="record", validate="many_to_one",
    ).sort_values(["record", "minute"]).reset_index(drop=True)


def validation_splits(rows, seed):
    splits = {}
    membership = []
    for fold in sorted(rows.fold.unique()):
        outer_train = rows[rows.fold != fold]
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        train, validation = next(splitter.split(outer_train, outer_train.label, outer_train.group))
        groups = {
            "train": set(outer_train.iloc[train].group),
            "validation": set(outer_train.iloc[validation].group),
            "test": set(rows.loc[rows.fold == fold, "group"]),
        }
        splits[fold] = groups
        membership.extend(
            dict(fold=int(fold), group=group, role=role)
            for role, names in groups.items() for group in sorted(names)
        )
    pd.DataFrame(membership).to_csv(OUTPUT / "group_splits.csv", index=False)
    return splits


def tabular_features(rows):
    features = []
    for record, part in rows.groupby("record", sort=False):
        with np.load(CACHE / f"{record}_beats.npz") as beats:
            rr, times, edr = (beats[key] for key in ("rr", "times", "edr"))
        valid = (rr >= .3) & (rr <= 2.0)
        features.extend(
            window_features(rr, times, edr, valid, (minute - 2) * 60) for minute in part.minute
        )
    return np.asarray(features)


def select_threshold(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    objective = tpr - fpr
    # Thresholds are descending; prefer the higher threshold at equal performance.
    selected = np.flatnonzero(np.isclose(objective, objective.max(), atol=1e-12, rtol=0))[0]
    return thresholds[selected], 0.5 * (1 + objective[selected])


def fit_scores(features, rows, train, evaluation, settings, build_model):
    if build_model is None:
        model = LGBMClassifier(
            n_estimators=100, num_leaves=15, random_state=settings["seed"], verbosity=-1,
            n_jobs=4,
        )
        model.fit(features[train], rows.label.to_numpy()[train])
        return model.predict_proba(features[evaluation])[:, 1]
    labels = torch.tensor(rows.label.to_numpy(), dtype=torch.float32, device=DEVICE)
    scores, _ = fit_fold(
        features, labels, torch.as_tensor(train, device=DEVICE), evaluation,
        settings, build_model, epochs=(EPOCHS,),
    )
    return scores[EPOCHS]


def fit_pipeline(name, features, rows, universe, splits, settings, build_model):
    columns = KEYS + ["group", "fold"]
    predictions, validation_rows, thresholds = [], [], []
    for fold, groups in splits.items():
        train = np.flatnonzero(rows.group.isin(groups["train"]))
        validation = np.flatnonzero(rows.group.isin(groups["validation"]))
        test = np.flatnonzero(rows.fold == fold)
        scores = fit_scores(
            features, rows, train, np.r_[validation, test], settings, build_model
        )
        val_scores, test_scores = np.split(scores, [len(validation)])
        val_labels = rows.iloc[validation].label
        threshold, balanced_accuracy = select_threshold(val_labels, val_scores)
        validation_rows.append(
            rows.iloc[validation][columns].rename(columns={"fold": "source_fold"})
            .assign(test_fold=int(fold), probability=val_scores)
        )
        predictions.append(
            rows.iloc[test][columns].assign(probability=test_scores)
        )
        thresholds.append(dict(
            fold=fold, threshold=threshold, validation_minutes=len(validation),
            validation_positives=int(val_labels.sum()),
            validation_balanced_accuracy=balanced_accuracy,
        ))
        print(f"{name}, fold {int(fold)}: validation threshold {threshold:.4f}", flush=True)

    threshold_table = pd.DataFrame(thresholds)
    decisions = universe[columns].merge(
        pd.concat(predictions), on=columns, how="left", validate="one_to_one"
    ).merge(threshold_table[["fold", "threshold"]], on="fold", validate="many_to_one")
    decisions["decision"] = np.where(
        decisions.probability.isna(), "abstain",
        np.where(decisions.probability >= decisions.threshold, "alert", "no_alert"),
    )
    folder = OUTPUT / name
    folder.mkdir(exist_ok=True)
    threshold_table.to_csv(folder / "thresholds.csv", index=False)
    pd.concat(validation_rows).to_csv(folder / "validation_predictions.csv", index=False)
    decisions.to_csv(folder / "decisions.csv", index=False)


def run():
    OUTPUT.mkdir(exist_ok=True)
    settings, _ = inputs()
    universe = candidates()
    splits = validation_splits(universe, settings["seed"])
    original = universe[universe.original].reset_index(drop=True)
    strict = universe[universe.strict].reset_index(drop=True)
    print(torch.cuda.get_device_name(DEVICE), flush=True)

    table = tabular_features(original)
    fit_pipeline("lightgbm", table, original, universe, splits, settings, None)
    series = context_windows(original)
    signals = series.to(DEVICE)
    for name, channels in (("cnn1d_rr", signals[:, :1]), ("cnn1d_rr_edr", signals)):
        fit_pipeline(name, channels, original, universe, splits, settings, network)
    del signals, channels
    stft = to_spectrogram(series).to(DEVICE)
    fit_pipeline("stft", stft, original, universe, splits, settings, spectral_network)
    del stft
    filters = wavelet_spectrum("shan1.0-1.0", DEVICE)
    shannon = torch.cat([cwt_map(batch.to(DEVICE), filters) for batch in series.split(64)])
    fit_pipeline("shannon", shannon, original, universe, splits, settings, spectral_network)
    del shannon, series
    strict_maps = to_spectrogram(context_windows(strict, CACHE)).to(DEVICE)
    fit_pipeline("stft_strict", strict_maps, strict, universe, splits, settings, spectral_network)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
