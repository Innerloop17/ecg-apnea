"""Separate expert event timing, minute decisions and ECG input attribution."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wfdb
import yaml

from dublin_transfer import DATA, read_ecg
from beat_symbol_audit import CACHE, coverage
from locked_boundary_transfer import OUTPUT, SERIES, event_intervals, load_ensemble, predict
from official_split_study import OUTPUT as SOURCE, deterministic_setup, feature_maps


@torch.inference_mode()
def context_attribution(models, maps):
    centers = 16 + 8 * np.arange(maps.shape[-1])
    differences = []
    for model, mean, scale in models:
        normalized = (maps - mean) / scale
        full = model(normalized).sigmoid().item()
        changes = np.zeros((2, 5))
        for channel in range(2):
            for block in range(5):
                perturbed = normalized.clone()
                frames = np.flatnonzero(centers // 60 == block).tolist()
                perturbed[:, channel, :, frames] = 0
                changes[channel, block] = full - model(perturbed).sigmoid().item()
        differences.append(changes)
    return np.mean(differences, axis=0)


def event_figure(row, event, events, models, lock):
    target = int(row.minute) * 60
    before, after = 50, 70
    path = DATA / f"{row.record}.rec"
    fig = plt.figure(figsize=(9.8, 7.8), layout="constrained")
    grid = fig.add_gridspec(4, 1, height_ratios=(1.35, 1, 1, 1))
    for index, (channel, label) in enumerate((("Flow", "Nasal airflow"), ("ribcage", "Chest effort"), ("SpO2", "SpO₂ (%)"))):
        ax = fig.add_subplot(grid[index])
        signal, fs, _, _ = read_ecg(path, channel)
        t = np.arange((target-before)*fs, (target+after)*fs)
        ax.plot(t / fs - target, signal[t], color="#29495e", lw=.9)
        for interval in events.itertuples():
            left, right = max(-before, interval.start_s-target), min(after, interval.end_s-target)
            if left < right:
                ax.axvspan(left, right, color="#e2bb79", alpha=.45, lw=0)
        ax.axvline(0, color="black", ls="--", lw=1)
        ax.set(xlim=(-before, after), ylabel=label)
        ax.spines[["top", "right"]].set_visible(False)
        if index < 2:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Seconds from the classified minute boundary (dashed line)")
    outcome = "true positive" if row.decision == "A" else "false negative"
    fig.suptitle(f"{row.record} · minute {row.minute}: {outcome}\n"
                 f"Expert obstructive apnea {event.start_s-target:+d} to {event.end_s-target:+d} s   |   "
                 f"ECG score {row.probability:.3f}, cutoff {lock['threshold']:.3f}", fontsize=13)
    inputs = feature_maps(pd.DataFrame([dict(record=row.record, minute=row.minute)]), SERIES, lock["model"])
    changes = context_attribution(models, inputs)
    ax = fig.add_subplot(grid[3])
    limit = max(.01, np.max(np.abs(changes)))
    ax.imshow(changes, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set(yticks=[0, 1], yticklabels=["RR", "EDR"], xticks=range(5),
           xticklabels=["−2", "−1", "target", "+1", "+2"],
           xlabel="Input minute relative to target",
           title="ECG evidence: change in score (original minus masked); not event timing")
    for (i, j), change in np.ndenumerate(changes):
        ax.text(j, i, f"{change:+.02f}", ha="center", va="center",
                color="white" if abs(change) > .6 * limit else "black")
    name = f"{row.record}_m{row.minute}_{outcome.replace(' ', '_')}.png"
    fig.savefig(OUTPUT / name, dpi=170)
    plt.close(fig)
    example = dict(record=row.record, minute=row.minute, score=row.probability, decision=row.decision,
                   reference="A", event=event.kind, onset_s=event.start_s, end_s=event.end_s,
                   onset_clock=event.clock, figure=name)
    attribution = [dict(record=row.record, minute=row.minute, channel=channel, relative_minute=j-2,
                        full_minus_masked=changes[i,j])
                   for i, channel in enumerate(("RR", "EDR")) for j in range(5)]
    return example, attribution


def unlabeled_figure(models, lock):
    data = Path(yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))["data"])
    target = 492 * 60
    ref = wfdb.rdann(str(data / "a04"), "apn")
    last = ref.sample[-1] // 6000
    clean = CACHE / "clean"
    row = pd.DataFrame([dict(record="a04", minute=492)])
    has_label = np.any(np.isin(ref.symbol, ("A", "N")) & (ref.sample // 6000 == 492))
    eligible = coverage(np.load(clean / "a04.npy", mmap_mode="r"), np.array([492]))[0]
    score = np.nan
    decision = "abstain"
    if eligible:
        maps = feature_maps(row, clean, lock["model"])
        score = predict(models, maps).item()
        decision = "A" if score >= lock["threshold"] else "N"
    row.assign(has_expert_label=has_label, last_labeled_minute=last, score=score,
               threshold=lock["threshold"], decision=decision).to_csv(OUTPUT / "unlabeled_example.csv", index=False)
    signal = wfdb.rdrecord(str(data / "a04r"), sampfrom=(target-60)*100, sampto=(target+120)*100)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9.5, 5.3), layout="constrained")
    for axis, channel, label in zip(axes, (2, 0, 3), ("Nasal airflow", "Chest effort", "SpO₂ (%)")):
        trace = signal.p_signal[:, channel]
        axis.plot(np.arange(len(trace))/100-60, trace, lw=.8, color="#29495e")
        axis.axvspan(0, 60, color="#abb6c1", alpha=.24)
        axis.axvline(0, ls="--", lw=1, color="black")
        axis.set_ylabel(label)
        axis.spines[["top","right"]].set_visible(False)
    axes[-1].set(xlabel="Seconds from minute 492 start", xlim=(-60,120))
    fig.suptitle(f"a04 · minute 492: no expert minute label (last label: {last})\n"
                 f"Locked ECG score {score:.3f} ({decision}) · gray = target minute, not a scored event", fontsize=13)
    fig.savefig(OUTPUT / "a04_m492_no_reference.png", dpi=170)
    plt.close(fig)


def run():
    lock = json.loads((SOURCE / "model_lock.json").read_text())
    models = load_ensemble(lock)
    if not models:
        return
    scores = pd.read_csv(OUTPUT / "predictions.csv")
    audit = pd.read_csv(OUTPUT / "alignment.csv").set_index("record")
    examples, attribution = [], []
    seen = set()
    for record, part in scores.groupby("record"):
        events = event_intervals(record, int(audit.loc[record, "start_clock_s"]))
        for row in part[part.label.eq(1) & part.decision.isin(["A", "N"])].itertuples():
            if row.decision in seen:
                continue
            active = events[(events.kind == "APNEA-O") & (events.start_s <= row.minute * 60) &
                            (row.minute * 60 < events.end_s)]
            if not active.empty:
                example, changes = event_figure(row, next(active.itertuples()), events, models, lock)
                examples.append(example)
                attribution.extend(changes)
                seen.add(row.decision)
        if len(seen) == 2:
            break
    table = pd.DataFrame(examples)
    table.to_csv(OUTPUT / "event_examples.csv", index=False)
    pd.DataFrame(attribution).to_csv(OUTPUT / "context_attribution.csv", index=False)
    print(table.to_string(index=False))
    unlabeled_figure(models, lock)


if __name__ == "__main__":
    deterministic_setup()
    run()
