"""Compare filter settings with both policy-specific and matched cohorts."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from audit import annotated_minutes
from experiments import spectral_network
from literature_filter import CACHE, local_rr_mask, prepare_record, to_spectrogram
from train import predict_cnn

OUTPUT = Path("experiments/09_filter_sensitivity")


def scores(rows: pd.DataFrame) -> dict:
    result = dict(
        minutes=len(rows),
        records=rows.record.nunique(),
        groups=rows.group.nunique(),
        positives=int(rows.label.sum()),
        prevalence=rows.label.mean(),
        classes=rows.label.nunique(),
    )
    result["AP"] = (
        average_precision_score(rows.label, rows.probability)
        if result["positives"]
        else np.nan
    )
    result["AUROC"] = (
        roc_auc_score(rows.label, rows.probability)
        if result["classes"] == 2
        else np.nan
    )
    return result


def channels_for(record, policy, grid):
    beats = np.load(CACHE / f"{record}_beats.npz")
    rr, times, edr = (beats[key] for key in ("rr", "times", "edr"))
    valid = (rr >= policy["rr_min"]) & (rr <= policy["rr_max"])
    if policy["local_tolerance"] is not None:
        valid &= local_rr_mask(rr, policy["local_tolerance"])
    kept = times[valid]
    channels = np.stack(
        [
            np.interp(grid, kept, value[valid], left=np.nan, right=np.nan)
            for value in (rr, edr)
        ]
    ).astype("float32")
    gaps = np.flatnonzero(np.diff(kept) > policy["max_gap_s"])
    for index in gaps:
        left = np.searchsorted(grid, kept[index], side="right")
        right = np.searchsorted(grid, kept[index + 1], side="left")
        channels[:, left:right] = np.nan
    return channels


def run() -> None:
    config = yaml.safe_load((OUTPUT / "settings.yaml").read_text(encoding="utf-8-sig"))
    study = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))
    old = pd.read_csv("experiments/07_cnn2d_relative_edr_power/predictions.csv")
    folds = old.groupby("record")[["group", "fold"]].first()
    rows, coverage, audit = [], [], []
    for record in sorted(folds.index):
        if not (CACHE / f"{record}_beats.npz").exists():
            prepare_record(Path(study["data"]), record)
        beats = np.load(CACHE / f"{record}_beats.npz")
        grid = np.arange(0, float(beats["duration"]), 0.25)
        annotated = annotated_minutes(Path(study["data"]), record).drop(
            columns="transition"
        )
        rows.append(
            annotated.assign(
                group=folds.loc[record, "group"], fold=folds.loc[record, "fold"]
            )
        )
        for policy in config["policies"]:
            folder = Path("cache/filter_sensitivity") / policy["name"]
            folder.mkdir(parents=True, exist_ok=True)
            channels = channels_for(record, policy, grid)
            np.save(folder / f"{record}.npy", channels)
            for row in annotated.itertuples():
                start = (row.minute - 2) * 240
                retained = np.isfinite(channels[:, start : start + 1200]).all()
                coverage.append(
                    (policy["name"], record, row.minute, row.label, retained)
                )
            audit.append(
                dict(
                    policy=policy["name"],
                    record=record,
                    missing_grid_fraction=np.isnan(channels[0]).mean(),
                )
            )
    cohort = pd.concat(rows, ignore_index=True)
    coverage = pd.DataFrame(
        coverage, columns=["policy", "record", "minute", "label", "retained"]
    )
    coverage.to_csv(OUTPUT / "coverage.csv", index=False)
    pd.DataFrame(audit).to_csv(OUTPUT / "signal_gaps.csv", index=False)
    accepted = coverage.pivot(
        index=["record", "minute", "label"], columns="policy", values="retained"
    )
    shared = accepted[accepted.all(axis=1)].reset_index()[["record", "minute", "label"]]
    all_metrics = []
    for evaluation in ("native", "matched"):
        for policy in config["policies"]:
            folder = OUTPUT / evaluation / policy["name"]
            folder.mkdir(parents=True, exist_ok=True)
            selected = (
                shared
                if evaluation == "matched"
                else coverage[(coverage.policy == policy["name"]) & coverage.retained][
                    ["record", "minute", "label"]
                ]
            )
            selected = cohort.merge(
                selected, on=["record", "minute", "label"], validate="one_to_one"
            )
            selected = selected.sort_values(["record", "minute"]).reset_index(drop=True)
            windows = []
            for record, part in selected.groupby("record", sort=False):
                signal = np.load(
                    Path("cache/filter_sensitivity") / policy["name"] / f"{record}.npy"
                )
                for minute in part.minute:
                    windows.append(signal[:, (minute - 2) * 240 : (minute + 3) * 240])
            inputs = to_spectrogram(torch.tensor(np.stack(windows)))
            labels = torch.tensor(selected.label.to_numpy(), dtype=torch.float32)
            selected["probability"] = np.nan
            fold_metrics = []
            for fold in sorted(selected.fold.unique()):
                test = np.flatnonzero(selected.fold == fold)
                train = np.flatnonzero(selected.fold != fold)
                selected.loc[test, "probability"] = predict_cnn(
                    inputs, labels, train, test, config, spectral_network
                )
                fold_metrics.append(dict(fold=int(fold), **scores(selected.iloc[test])))
                print(evaluation, policy["name"], "fold", int(fold), flush=True)
            selected.assign(model=policy["name"]).to_csv(
                folder / "predictions.csv", index=False
            )
            pooled = scores(selected)
            pd.DataFrame(fold_metrics + [dict(fold="pooled", **pooled)]).to_csv(
                folder / "metrics.csv", index=False
            )
            all_metrics.append(
                dict(evaluation=evaluation, policy=policy["name"], **pooled)
            )
            pd.DataFrame(all_metrics).to_csv(OUTPUT / "comparison.csv", index=False)
            del inputs, windows


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
