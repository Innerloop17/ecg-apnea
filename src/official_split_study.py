"""Recording-split ablations, paired training seeds and source-only model locking."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import torch

from beat_symbol_audit import CACHE, OUTPUT as BEAT_AUDIT
from experiments import spectral_network
from gpu_training_budget import DEVICE, fit_fold
from literature_filter import to_spectrogram
from operating_points import select_threshold
from time_frequency_comparison import cwt_map
from wavelet_sweep import wavelet_spectrum

OUTPUT = Path("experiments/24_official_split_seeds")
SEEDS = (42, 123, 2026)
KEYS = ["record", "minute"]
RANK = ["AP", "PR_AUC_trap", "AUROC"]


def ranked(rows):
    precision, recall, _ = precision_recall_curve(rows.label, rows.probability)
    return dict(AP=average_precision_score(rows.label, rows.probability),
                PR_AUC_trap=auc(recall, precision),
                AUROC=roc_auc_score(rows.label, rows.probability))


def performance(rows, threshold):
    scored = rows.dropna(subset="probability")
    positive = rows.label.eq(1)
    flagged = rows.probability.ge(threshold)
    missing = rows.probability.isna()
    nights = []
    for record, night in scored.groupby("record"):
        if night.label.nunique() == 2:
            nights.append(dict(record=record, scored=len(night), prevalence=night.label.mean(),
                               **ranked(night)))
    per_night = pd.DataFrame(nights, columns=["record", "scored", "prevalence", *RANK])
    ranks = ranked(scored) if scored.label.nunique() == 2 else dict.fromkeys(RANK, np.nan)
    tp, fp = int((positive & flagged).sum()), int((~positive & flagged).sum())
    fn = int((positive & ~flagged & ~missing).sum())
    tn = int((~positive & ~flagged & ~missing).sum())
    summary = dict(candidates=len(rows), scored=len(scored), nights=rows.record.nunique(),
                   mixed_scored_nights=len(per_night), positives=int(positive.sum()),
                   scored_prevalence=scored.label.mean(), coverage=len(scored) / len(rows),
                   **ranks, **{f"within_{metric}": per_night[metric].mean() for metric in RANK},
                   threshold=threshold, tp=tp, fp=fp, tn=tn, fn_scored=fn,
                   unscored_a=int((positive & missing).sum()), unscored_n=int((~positive & missing).sum()),
                   all_a_flagged=tp / positive.sum() if positive.any() else np.nan,
                   false_alerts_per_1000=1000 * fp / len(rows),
                   sensitivity=tp / (tp + fn) if tp + fn else np.nan,
                   specificity=tn / (tn + fp) if tn + fp else np.nan,
                   precision=tp / (tp + fp) if tp + fp else np.nan)
    return summary, per_night


def source_candidates():
    rows = pd.read_csv(BEAT_AUDIT / "candidates.csv").sort_values(KEYS).reset_index(drop=True)
    learn = rows[rows.split.eq("learn")]
    groups = learn.record.replace({"c06": "c05"})
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    rows["fold"] = -1
    for fold, (_, validation) in enumerate(splitter.split(learn.record, learn.label, groups), 1):
        rows.loc[learn.index[validation], "fold"] = fold
    return rows


def feature_maps(rows, folder, representation):
    filters = wavelet_spectrum("shan1.0-1.0", DEVICE) if representation == "shannon" else None
    result = torch.empty((len(rows), 2, 16, 34), device=DEVICE)
    for record, part in rows.reset_index(drop=True).groupby("record", sort=False):
        series = np.load(folder / f"{record}.npy", mmap_mode="r")
        for start in range(0, len(part), 32):
            batch = part.iloc[start:start + 32]
            windows = torch.from_numpy(np.stack([
                series[:, (m - 2) * 240:(m + 3) * 240] for m in batch.minute
            ]))
            maps = to_spectrogram(windows) if filters is None else cwt_map(windows.to(DEVICE), filters)
            result[batch.index[0]:batch.index[-1] + 1] = maps.to(DEVICE)
    return result


def fit(features, rows, train, evaluation, seed, checkpoint=None):
    labels = torch.tensor(rows.label.to_numpy(), device=DEVICE, dtype=torch.float32)
    scores, _ = fit_fold(features, labels, torch.as_tensor(np.flatnonzero(train), device=DEVICE),
                         np.flatnonzero(evaluation), {"seed": seed, "batch_size": 64},
                         spectral_network, epochs=(10,), checkpoint=checkpoint)
    return scores[10]


def beat_ablation():
    universe = source_candidates()
    summaries, predictions = [], []
    for pair in (("legacy", "clean"), ("strict", "label_keep")):
        common = universe[list(pair)].all(axis=1)
        for policy in pair:
            rows = universe[universe[policy]].copy().reset_index(drop=True)
            shared = rows[list(pair)].all(axis=1)
            train = rows.fold.gt(1) & shared
            validation = rows.fold.eq(1) & shared
            test = rows.split.eq("test")
            maps = feature_maps(rows, CACHE / policy, "stft")
            evaluation = validation | test
            evaluated = rows[evaluation].assign(probability=fit(maps, rows, train, evaluation, 42))
            val = evaluated[evaluated.fold.eq(1)]
            threshold, _ = select_threshold(val.label, val.probability)
            held_out = universe[universe.split.eq("test")].merge(
                evaluated.loc[evaluated.split.eq("test"), KEYS + ["probability"]],
                on=KEYS, how="left", validate="one_to_one")
            predictions.append(held_out.assign(policy=policy, threshold=threshold))
            common_test = held_out[list(pair)].all(axis=1)
            for scope, selected in (("all_candidates", held_out), ("matched", held_out[common_test])):
                stats, _ = performance(selected, threshold)
                summaries.append(dict(policy=policy, scope=scope, fit_minutes=int(train.sum()),
                                      validation_minutes=len(val), **stats))
            print(f"{policy}: {common.sum()} common source targets; {len(val)} validation", flush=True)
            del maps
    pd.concat(predictions, ignore_index=True).to_csv(BEAT_AUDIT / "test_predictions.csv", index=False)
    pd.DataFrame(summaries).to_csv(BEAT_AUDIT / "test_summary.csv", index=False)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_study():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    models = CACHE / "models"
    models.mkdir(parents=True, exist_ok=True)
    universe = source_candidates()
    universe[["record", "split", "fold"]].drop_duplicates().to_csv(OUTPUT / "record_split.csv", index=False)
    rows = universe[universe.clean].reset_index(drop=True)
    learn = rows.split.eq("learn")
    test = rows.split.eq("test")
    scores = []
    summaries, nights = [], []
    thresholds = {}
    for name in ("stft", "shannon"):
        maps = feature_maps(rows, CACHE / "clean", name)
        individual = []
        for seed in SEEDS:
            probability = np.empty(len(rows), dtype=np.float32)
            for fold in range(1, 6):
                validate = rows.fold.eq(fold)
                probability[validate] = fit(maps, rows, learn & ~validate, validate, seed)
            probability[test] = fit(maps, rows, learn, test, seed, models / f"{name}_{seed}.pt")
            individual.append(probability)
            print(f"{name}, seed {seed}: five learning folds and full refit complete", flush=True)
        del maps
        ensemble = np.stack(individual).mean(axis=0)
        for seed, probability in zip([*SEEDS, "ensemble"], [*individual, ensemble]):
            cutoff, _ = select_threshold(rows.loc[learn, "label"], probability[learn])
            if seed == "ensemble":
                thresholds[name] = float(cutoff)
            predictions = universe[KEYS + ["split", "fold", "label"]].merge(
                rows[KEYS].assign(probability=probability), on=KEYS, how="left", validate="one_to_one")
            scores.append(predictions.assign(model=name, seed=seed, threshold=cutoff))
            for split, part in predictions.groupby("split"):
                stats, per_night = performance(part, cutoff)
                summaries.append(dict(model=name, seed=seed, split=split, **stats))
                nights.append(per_night.assign(model=name, seed=seed, split=split))
    summary = pd.DataFrame(summaries)
    source = summary[summary.split.eq("learn") & summary.seed.isin(SEEDS)]
    deltas = (source[source.model.eq("shannon")].set_index("seed")[["AP", "within_AP"]] -
              source[source.model.eq("stft")].set_index("seed")[["AP", "within_AP"]])
    chosen = "shannon" if (deltas > 0).all().all() else "stft"
    lock = dict(model=chosen, threshold=thresholds[chosen], seeds=list(SEEDS),
                preprocessing="clean", training="all 35 official learning recordings",
                selection="learning out-of-fold pooled and within-night AP; paired seeds",
                ensemble="arithmetic mean of seed probabilities", locked_utc=datetime.now(timezone.utc).isoformat(),
                weights={f"{chosen}_{s}.pt": checksum(models / f"{chosen}_{s}.pt") for s in SEEDS},
                splits_sha256=checksum(OUTPUT / "record_split.csv"),
                protocol_sha256=checksum(OUTPUT / "protocol.md"), python=platform.python_version(),
                torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(DEVICE),
                sklearn=sklearn.__version__, deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    (OUTPUT / "model_lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    pd.concat(scores, ignore_index=True).to_csv(OUTPUT / "predictions.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    pd.concat(nights, ignore_index=True).to_csv(OUTPUT / "within_night.csv", index=False)
    deltas.to_csv(OUTPUT / "learning_seed_differences.csv")
    sample = summary[summary.seed.isin(SEEDS)]
    sample.groupby(["split", "model"])[RANK + [f"within_{m}" for m in RANK]].agg(["mean", "std"]).to_csv(
        OUTPUT / "seed_spread.csv")
    print(f"Locked {chosen} at {thresholds[chosen]:.6f}.", flush=True)


def deterministic_setup():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("beats", "seeds"))
    step = parser.parse_args().step
    deterministic_setup()
    (beat_ablation if step == "beats" else seed_study)()
