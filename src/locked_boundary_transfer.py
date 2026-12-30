"""Score independent Dublin recordings without access to their event labels."""

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import torch

from beat_symbol_audit import CACHE, coverage
from dublin_transfer import DATA, read_ecg, respiratory_series, seconds
from experiments import spectral_network
from official_split_study import (
    DEVICE, OUTPUT as SOURCE, checksum, deterministic_setup, feature_maps, performance,
)

OUTPUT = Path("experiments/25_locked_boundary_transfer")
SERIES = CACHE / "dublin"


def load_ensemble(lock):
    models = []
    for filename, digest in lock["weights"].items():
        path = CACHE / "models" / filename
        if checksum(path) != digest:
            print(f"Checkpoint differs from the source lock: {filename}")
            return []
        fit = torch.load(path, map_location=DEVICE, weights_only=True)
        network = spectral_network(2).to(DEVICE).eval()
        network.load_state_dict(fit["state"])
        models.append((network, fit["mean"], fit["scale"]))
    return models


@torch.inference_mode()
def predict(models, maps):
    return torch.stack([network((maps - mean) / scale).sigmoid()
                        for network, mean, scale in models]).mean(0)


def event_intervals(record, clock):
    rows = []
    path = DATA / f"{record}_respevt.txt"
    for line in path.read_text(encoding="latin-1").splitlines():
        terms = line.split()
        if len(terms) >= 3 and terms[1].startswith(("APNEA-", "HYP-")):
            start = (seconds(terms[0]) - clock) % 86400
            duration = int(line[25:34].split()[0])
            rows.append((start, start + duration, terms[1], terms[0]))
    return pd.DataFrame(rows, columns=["start_s", "end_s", "kind", "clock"])


def score_record(path, lock, models):
    ecg, fs, clock, unit = read_ecg(path)
    record = path.stem
    duration = int(len(ecg) / fs)
    series_path = SERIES / f"{record}.npy"
    if not series_path.exists():
        existing = Path("cache/dublin") / f"{record}_rr_edr.npy"
        if existing.exists():
            shutil.copyfile(existing, series_path)
        else:
            ecg = resample_poly(ecg, 100, fs).astype(np.float32)
            series, _ = respiratory_series(ecg, record == "ucddb023")
            np.save(series_path, series)
    minutes = np.arange(2, duration // 60 - 2)
    rows = pd.DataFrame(dict(record=record, minute=minutes))
    eligible = coverage(np.load(series_path), minutes)
    rows["probability"] = np.nan
    if eligible.any():
        maps = feature_maps(rows[eligible], SERIES, lock["model"])
        rows.loc[eligible, "probability"] = torch.cat([
            predict(models, batch) for batch in maps.split(64)
        ]).cpu().numpy()

    # Respiratory labels and sleep stage enter only after scoring.
    events = event_intervals(record, clock)
    active = np.zeros(duration, dtype=bool)
    for event in events.itertuples():
        active[event.start_s:event.end_s] = True
    stages = np.loadtxt(DATA / f"{record}_stage.txt", dtype=int)
    rows = rows[rows.minute * 2 + 1 < len(stages)].copy()
    m = rows.minute.to_numpy()
    rows["stage"] = stages[m * 2]
    rows["sleep_minute"] = np.isin(stages[m * 2], (1, 2, 3, 4, 5)) & np.isin(stages[m * 2 + 1], (1, 2, 3, 4, 5))
    rows["label"] = active[m * 60].astype(int)
    rows["overlap_s"] = active[(60 * m[:, None]) + np.arange(60)].sum(axis=1)
    known = rows.stage.isin(range(6))
    note = dict(record=record, duration_s=duration, start_clock_s=clock, native_fs=fs,
                edf_unit=unit, events=len(events), events_past_end=int((events.end_s > duration).sum()),
                complete_context=len(minutes), within_staging=len(rows), known_boundary=int(known.sum()))
    return rows[known], note


def run():
    lock = json.loads((SOURCE / "model_lock.json").read_text())
    models = load_ensemble(lock)
    if not models:
        return
    SERIES.mkdir(exist_ok=True, parents=True)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    records = [name for name in (DATA / "RECORDS").read_text().split() if name.endswith(".rec")]
    parts, audits = zip(*(score_record(DATA / name, lock, models) for name in records))
    rows = pd.concat(parts, ignore_index=True)
    threshold = lock["threshold"]
    rows["decision"] = np.where(rows.probability.isna(), "abstain",
                                np.where(rows.probability >= threshold, "A", "N"))
    rows.to_csv(OUTPUT / "predictions.csv", index=False)
    pd.DataFrame(audits).to_csv(OUTPUT / "alignment.csv", index=False)
    summaries, nights = [], []
    for scope, selected in (("all_known", rows), ("sleep_only", rows[rows.sleep_minute])):
        for rule, labels in (("boundary", selected.label), ("any_overlap", selected.overlap_s.gt(0))):
            summary, per_night = performance(selected.assign(label=labels.astype(int)), threshold)
            summaries.append(dict(scope=scope, rule=rule, model=lock["model"], **summary))
            nights.append(per_night.assign(scope=scope, rule=rule))
    pd.DataFrame(summaries).to_csv(OUTPUT / "summary.csv", index=False)
    pd.concat(nights).to_csv(OUTPUT / "within_night.csv", index=False)
    shutil.copyfile(SOURCE / "model_lock.json", OUTPUT / "source_lock.json")
    print(pd.DataFrame(summaries)[["scope", "rule", "candidates", "coverage", "AP", "AUROC",
                                   "within_AP", "fp", "tp", "unscored_a"]].to_string(index=False))


if __name__ == "__main__":
    deterministic_setup()
    run()
