"""Frozen PatchTST probes and a trained spectrogram CNN across participant budgets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.torch import load_file
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from transformers import PatchTSTConfig, PatchTSTModel

from gpu_training_budget import DEVICE
from literature_filter import to_spectrogram
from model_extensions import inputs
from official_split_study import deterministic_setup, fit

OUTPUT = Path("experiments/26_frozen_patch_probe")
WEIGHTS = Path("cache/patchtst_etth1")
SEED = 42


def encoder(pretrained):
    config = PatchTSTConfig.from_pretrained(WEIGHTS)
    config.num_input_channels = 2
    config.do_mask_input = False
    torch.manual_seed(SEED)
    model = PatchTSTModel(config)
    if pretrained:
        checkpoint = load_file(str(WEIGHTS / "model.safetensors"))
        encoder_weights = {
            name.removeprefix("model."): value
            for name, value in checkpoint.items()
            if name.startswith("model.")
        }
        model.load_state_dict(encoder_weights)
    return model.eval().to(DEVICE)


@torch.inference_mode()
def extract(rows):
    models = {name: encoder(name == "pretrained") for name in ("pretrained", "random")}
    features = {name: [] for name in models}
    maps = []
    for record, part in rows.groupby("record", sort=False):
        series = np.load(f"cache/{record}.npy", mmap_mode="r")
        for start in range(0, len(part), 32):
            minutes = part.minute.iloc[start : start + 32]
            windows = np.stack([
                series[:, (minute - 2) * 240 : (minute + 3) * 240]
                for minute in minutes
            ])
            maps.append(to_spectrogram(torch.from_numpy(windows)))
            signal = resample_poly(windows, 32, 75, axis=-1, padtype="line")
            batch = torch.from_numpy(signal.transpose(0, 2, 1).copy()).to(DEVICE)
            for name, model in models.items():
                hidden = model(past_values=batch).last_hidden_state
                features[name].append(hidden[:, :, 0].flatten(1).cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in features.items()}, torch.cat(maps).to(DEVICE)


def evaluate(rows, features, maps, subset_seed, budgets):
    output, memberships = [], []
    for fold in sorted(rows.fold.unique()):
        test = rows.fold == fold
        available = sorted(rows.loc[~test, "group"].unique())
        groups = np.random.default_rng(subset_seed + int(fold)).permutation(available)
        for budget in budgets:
            chosen = groups if budget == "all" else groups[:budget]
            train = rows.group.isin(chosen)
            memberships.extend(dict(subset_seed=subset_seed, fold=fold, budget=budget, group=g) for g in chosen)
            probabilities = {}
            for name, values in features.items():
                probe = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1500))
                probe.fit(values[train], rows.label[train])
                probabilities[name] = probe.predict_proba(values[test])[:, 1]
            probabilities["cnn"] = fit(maps, rows, train, test, SEED)
            for name, scores in probabilities.items():
                output.append(rows.loc[test, ["record", "minute", "label", "group", "fold"]].assign(
                    budget=budget, model=name, probability=scores))
            print(f"Subset seed {subset_seed}, fold {int(fold)}, {len(chosen)} training groups", flush=True)
    scores = pd.concat(output, ignore_index=True)
    summary = []
    for (budget, model), part in scores.groupby(["budget", "model"], sort=False):
        summary.append(dict(subset_seed=subset_seed, budget=budget, model=model, minutes=len(part),
                            AP=average_precision_score(part.label, part.probability),
                            AUROC=roc_auc_score(part.label, part.probability)))
    return scores, pd.DataFrame(summary), pd.DataFrame(memberships)


def run(repeats):
    deterministic_setup()
    _, rows = inputs()
    OUTPUT.mkdir(exist_ok=True)
    features, maps = extract(rows)
    if repeats:
        runs = [evaluate(rows, features, maps, seed, (4, 8)) for seed in (123, 2026, 42)]
        folder = OUTPUT / "subset_sensitivity"
        folder.mkdir(exist_ok=True)
        pd.concat([scores.assign(subset_seed=summary.subset_seed.iloc[0])
                   for scores, summary, _ in runs]).to_csv(folder / "predictions.csv.gz", index=False)
        summary = pd.concat([result[1] for result in runs])
        pd.concat([result[2] for result in runs]).to_csv(folder / "training_groups.csv", index=False)
    else:
        scores, summary, groups = evaluate(rows, features, maps, SEED, (4, 8, 16, "all"))
        folder = OUTPUT
        scores.to_csv(folder / "predictions.csv.gz", index=False)
        groups.drop(columns="subset_seed").to_csv(folder / "training_groups.csv", index=False)
        summary = summary.drop(columns="subset_seed")
    summary.to_csv(folder / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat-subsets", action="store_true")
    run(parser.parse_args().repeat_subsets)
