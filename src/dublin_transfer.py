"""Frozen-model transfer to the Dublin overnight polysomnograms."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt
import torch
from wfdb.processing import xqrs_detect

from context_and_unfiltered_ecg import spectral_features
from context_length import paired_deltas
from download import dublin_records
from evaluate import metrics
from gpu_training_budget import DEVICE
from literature_filter import resample
from raw_ecg_factorial import CHECKPOINTS as RAW_MODELS, SAMPLES, WaveformCNN
from temporal_transformer import CHECKPOINTS as MAP_MODELS, frozen_predictions

DATA = Path("data/dublin")
CACHE = Path("cache/dublin")
OUTPUT = Path("experiments/21_dublin_transfer")
BANDPASS = butter(3, (0.5, 40), fs=100, btype="bandpass", output="sos")


def seconds(clock):
    hours, minutes, seconds = map(int, clock.split(":"))
    return 3600 * hours + 60 * minutes + seconds


def read_ecg(path, channel_name="ECG"):
    with path.open("rb") as stream:
        header = stream.read(256)
        channels = int(header[252:256])
        header_bytes = int(header[184:192])
        signal_header = stream.read(channels * 256).decode("ascii")

    def field(offset, width):
        return [signal_header[offset * channels + index * width :
                              offset * channels + (index + 1) * width].strip()
                for index in range(channels)]

    channel = field(0, 16).index(channel_name)
    samples = np.asarray(field(216, 8), dtype=int)
    start = samples[:channel].sum()
    stop = start + samples[channel]
    signal = np.memmap(path, dtype="<i2", mode="r", offset=header_bytes,
                       shape=(int(header[236:244]), samples.sum()))
    raw = signal[:, start:stop].astype(np.float32).reshape(-1)
    pmin, pmax = (float(field(offset, 8)[channel]) for offset in (104, 112))
    dmin, dmax = (float(field(offset, 8)[channel]) for offset in (120, 128))
    physical = (raw - dmin) * ((pmax - pmin) / (dmax - dmin)) + pmin
    clock = seconds(header[176:184].decode("ascii").replace(".", ":"))
    fs = int(samples[channel] / float(header[244:252]))
    return physical, fs, clock, field(96, 8)[channel]


def labels(record, clock, duration):
    observed = np.zeros(duration, dtype=bool)
    events, outside = 0, 0
    for line in (DATA / f"{record}_respevt.txt").read_text(encoding="latin-1").splitlines():
        terms = line.split()
        if len(terms) < 3 or not terms[1].startswith(("APNEA-", "HYP-")):
            continue
        onset = (seconds(terms[0]) - clock) % (24 * 3600)
        length = int(line[25:34].split()[0])
        events += 1
        outside += int(onset + length > duration)
        observed[onset : onset + length] = True
    stages = np.loadtxt(DATA / f"{record}_stage.txt", dtype=int)
    count = min(len(stages) // 2, duration // 60)
    valid = np.isin(stages[:count * 2].reshape(-1, 2), (1, 2, 3, 4, 5)).all(axis=1)
    overlap = observed[:count * 60].reshape(-1, 60).sum(axis=1)
    minute = np.arange(count)
    eligible = valid & (minute >= 2) & (minute + 3 <= duration // 60)
    return (
        pd.DataFrame(dict(record=record, minute=minute[eligible], overlap=overlap[eligible])),
        events, outside,
    )


def block_qrs(ecg):
    detected = []
    block = 5 * SAMPLES
    margin = 1000
    for start in range(0, len(ecg), block):
        left = max(0, start - margin)
        stop = min(start + block + margin, len(ecg))
        peaks = xqrs_detect(ecg[left:stop], fs=100, verbose=False) + left
        detected.extend(peaks[(peaks >= start) & (peaks < start + block)])
    return detected


def respiratory_series(ecg, blocks):
    filtered = sosfiltfilt(BANDPASS, ecg)
    detected = block_qrs(ecg) if blocks else xqrs_detect(ecg, fs=100, verbose=False)
    peaks = np.unique([
        max(0, peak - 6) + np.argmax(np.abs(filtered[max(0, peak - 6) : peak + 7]))
        for peak in detected
    ]).astype(int)
    peaks = peaks[peaks >= 12]
    grid = np.arange(0, len(ecg) / 100, 0.25)
    rr = np.diff(peaks) / 100
    baseline = np.median(filtered[peaks[1:, None] - np.arange(7, 13)], axis=1)
    edr = filtered[peaks[1:]] - baseline
    valid = (rr >= 0.3) & (rr <= 2.0)
    if not valid.any():
        return np.full((2, len(grid)), np.nan, dtype=np.float32), len(peaks)
    return resample(peaks[1:] / 100, rr, edr, valid, grid, 3), len(peaks)


def prepare_record(path, resume):
    record = path.stem
    ecg, fs, clock, unit = read_ecg(path)
    ecg_path = CACHE / f"{record}_ecg.npy"
    series_path = CACHE / f"{record}_rr_edr.npy"
    blocks = record == "ucddb023"
    if resume and ecg_path.exists() and series_path.exists():
        ecg = np.load(ecg_path)
        series = np.load(series_path)
    else:
        ecg = resample_poly(ecg, 100, fs).astype(np.float32)
        series, _ = respiratory_series(ecg, blocks)
        np.save(ecg_path, ecg)
        np.save(series_path, series)
    rows, event_count, events_outside = labels(record, clock, len(ecg) // 100)
    rows["rr_eligible"] = [
        np.isfinite(series[:, (minute - 2) * 240 : (minute + 3) * 240]).all()
        for minute in rows.minute
    ]
    rows["raw_eligible"] = [
        np.isfinite(ecg[(minute - 2) * SAMPLES : (minute + 3) * SAMPLES]).all()
        for minute in rows.minute
    ]
    note = dict(record=record, native_fs=fs, edf_unit=unit, start_seconds=clock,
                events=event_count, events_outside=events_outside, detector_mode="blocks" if blocks else "whole_record",
                candidate_minutes=len(rows), rr_eligible=int(rows.rr_eligible.sum()))
    print(f"{record}: {len(rows)} candidates, {rows.rr_eligible.sum()} RR/EDR eligible; {events_outside} events outside ECG", flush=True)
    return rows, note


def prepare(resume=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = dublin_records(DATA / "RECORDS")
    results = [prepare_record(DATA / f"{record}.rec", resume) for record in records]
    candidates, notes = zip(*results)
    pd.concat(candidates, ignore_index=True).to_csv(OUTPUT / "candidates.csv", index=False)
    pd.DataFrame(notes).to_csv(OUTPUT / "alignment_audit.csv", index=False)


def dublin_windows(record, minutes, radius):
    channels = np.load(CACHE / f"{record}_rr_edr.npy")
    return np.stack([
        channels[:, (minute - radius) * 240 : (minute + radius + 1) * 240]
        for minute in minutes
    ])


@torch.inference_mode()
def waveform_predictions(name, checkpoint, cohort):
    model = WaveformCNN().to(DEVICE).eval()
    model.load_state_dict(checkpoint["state"])
    mean = checkpoint["mean"].to(DEVICE)
    scale = checkpoint["scale"].to(DEVICE)
    radius = checkpoint["radius"]
    scores = []
    for record, part in cohort.groupby("record", sort=False):
        signal = np.load(CACHE / f"{record}_ecg.npy")
        signal = signal[: (len(signal) // SAMPLES) * SAMPLES].reshape(-1, SAMPLES)
        if name.startswith("bandpass"):
            signal = sosfiltfilt(BANDPASS, signal, axis=1).astype(np.float32)
        for minutes in np.array_split(part.minute.to_numpy(dtype=int), 8):
            if not len(minutes):
                continue
            offsets = minutes[:, None] + np.arange(-radius, radius + 1)
            windows = torch.from_numpy(signal[offsets].reshape(len(minutes), (2 * radius + 1) * SAMPLES)).to(DEVICE)
            scores.extend(model((windows - mean) / scale).sigmoid().cpu().numpy())
    return np.asarray(scores)


def summarize(rows, rule, scope="native"):
    scored = rows.dropna(subset=["probability"])
    positive = rows.label.eq(1)
    alerts = rows.alert.eq(True)
    return dict(model=rows.model.iloc[0], rule=rule, scope=scope, candidates=len(rows),
                positives=int(positive.sum()), coverage=len(scored) / len(rows),
                **metrics(scored), alerted_positives=int((positive & alerts).sum()),
                all_candidate_sensitivity=(positive & alerts).sum() / positive.sum())


def score():
    cohort = pd.read_csv(OUTPUT / "candidates.csv").assign(group=lambda rows: rows.record)
    covered = cohort[cohort.rr_eligible]
    raw = cohort[cohort.raw_eligible]
    maps = spectral_features(covered, 2, dublin_windows).to(DEVICE)
    predictions = []
    for name in ("cnn2d", "global", "local", "raw_1min", "raw_5min", "bandpass_1min", "bandpass_5min"):
        source = MAP_MODELS if name in ("cnn2d", "global", "local") else RAW_MODELS
        checkpoint = torch.load(source / f"{name}.pt", map_location="cpu", weights_only=True)
        if source == MAP_MODELS:
            selected, scores = covered, frozen_predictions(checkpoint, maps)
        else:
            selected, scores = raw, waveform_predictions(name, checkpoint, raw)
        scored = selected[["record", "minute"]].assign(probability=scores)
        result = cohort.merge(scored, on=["record", "minute"], how="left", validate="one_to_one")
        predictions.append(result.assign(model=name, threshold=checkpoint["threshold"],
                                         alert=result.probability.ge(checkpoint["threshold"])))
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_csv(OUTPUT / "predictions.csv", index=False)
    results = []
    for overlap in (1, 10):
        labeled = predictions.assign(label=predictions.overlap.ge(overlap).astype(int))
        for _, rows in labeled.groupby("model"):
            results.append(summarize(rows, overlap))
            results.append(summarize(rows[rows.rr_eligible & rows.raw_eligible], overlap, "common"))
    table = pd.DataFrame(results)
    table.to_csv(OUTPUT / "summary.csv", index=False)
    matched = predictions[predictions.model.isin(("global", "cnn2d"))].dropna(subset=["probability"])
    matched = matched.assign(fold=0, label=matched.overlap.ge(1).astype(int))
    paired_deltas(matched, "model", "global", "cnn2d").to_csv(
        OUTPUT / "paired_global_vs_cnn.csv", index=False
    )
    print(table.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "score"))
    parser.add_argument("--resume", action="store_true", help="Reuse ECG preprocessing from the same settings.")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(resume=args.resume)
    else:
        score()

