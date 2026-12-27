"""RR plausibility and local outlier filtering adapted from PhysioNet apdet."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
import yaml
from scipy.ndimage import convolve1d
from scipy.signal import butter, sosfiltfilt

from evaluate import metrics
from experiments import spectral_map, spectral_network
from train import predict_cnn

OUTPUT = Path("experiments/08_literature_rr_filter")
CACHE = Path("cache/literature_rr")


def local_rr_mask(rr: np.ndarray, tolerance: float = 0.2) -> np.ndarray:
    plausible = (rr >= 0.4) & (rr <= 2.0)
    # Twenty neighbours on each side, excluding the centre and implausible RR.
    kernel = np.ones(41)
    kernel[20] = 0
    total = convolve1d(np.where(plausible, rr, 0), kernel, mode="constant")
    count = convolve1d(plausible.astype(float), kernel, mode="constant")
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    return plausible & (np.abs(rr - mean) <= tolerance * mean)


def resample(times, rr, edr, valid, grid, max_gap):
    kept = times[valid]
    channels = np.stack(
        [
            np.interp(grid, kept, value[valid], left=np.nan, right=np.nan)
            for value in (rr, edr)
        ]
    ).astype("float32")
    for left, right in zip(kept[:-1], kept[1:]):
        if right - left > max_gap:
            channels[:, (grid > left) & (grid < right)] = np.nan
    return channels


def prepare_record(folder: Path, record: str):
    path = str(folder / record)
    raw = wfdb.rdrecord(path)
    ecg = sosfiltfilt(
        butter(3, [0.5, 40], fs=raw.fs, btype="bandpass", output="sos"),
        raw.p_signal[:, 0],
    )
    peaks = []
    for sample in wfdb.rdann(path, "qrs").sample:
        left = max(0, sample - 6)
        peaks.append(left + np.argmax(np.abs(ecg[left : sample + 7])))
    peaks = np.unique(peaks)
    peaks = peaks[peaks >= 12]
    rr = np.diff(peaks) / raw.fs
    times = peaks[1:] / raw.fs
    baseline = np.median(ecg[peaks[1:, None] - np.arange(7, 13)], axis=1)
    edr = ecg[peaks[1:]] - baseline
    np.savez(
        CACHE / f"{record}_beats.npz",
        rr=rr,
        times=times,
        edr=edr,
        duration=len(ecg) / raw.fs,
    )
    valid = local_rr_mask(rr)
    grid = np.arange(0, len(ecg) / raw.fs, 0.25)
    ann = wfdb.rdann(path, "apn")
    annotations = []
    for sample, symbol in zip(ann.sample, ann.symbol):
        minute = int(sample // (60 * raw.fs))
        if (
            minute >= 2
            and (minute + 3) * 60 * raw.fs <= len(ecg)
            and symbol in ("A", "N")
        ):
            annotations.append((minute, int(symbol == "A")))
    coverage = []
    for gap in (2, 3, 5):
        channels = resample(times, rr, edr, valid, grid, gap)
        for minute, label in annotations:
            window = channels[:, (minute - 2) * 240 : (minute + 3) * 240]
            coverage.append((record, minute, label, gap, np.isfinite(window).all()))
        if gap == 3:
            np.save(CACHE / f"{record}.npy", channels)
    stats = dict(
        record=record,
        intervals=len(rr),
        outside_range=int(((rr < 0.4) | (rr > 2)).sum()),
        local_outliers=int(((rr >= 0.4) & (rr <= 2) & ~valid).sum()),
        kept_intervals=int(valid.sum()),
    )
    print(record, stats["kept_intervals"], "/", len(rr), "intervals", flush=True)
    return coverage, stats


def to_spectrogram(windows):
    result = torch.cat([spectral_map(batch) for batch in windows.split(128)])
    edr = result[:, 1]
    edr -= edr.mean(dim=(1, 2), keepdim=True)
    return result


def run() -> None:
    OUTPUT.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    settings = yaml.safe_load(
        Path("configs/study.yaml").read_text(encoding="utf-8-sig")
    )
    old = pd.read_csv("experiments/07_cnn2d_relative_edr_power/predictions.csv")
    old = old.sort_values(["record", "minute"]).reset_index(drop=True)
    coverage, stats = [], []
    for record in sorted(old.record.unique()):
        rows, summary = prepare_record(Path(settings["data"]), record)
        coverage.extend(rows)
        stats.append(summary)
    coverage = pd.DataFrame(
        coverage, columns=["record", "minute", "label", "max_gap_s", "retained"]
    )
    coverage.to_csv(OUTPUT / "coverage.csv", index=False)
    pd.DataFrame(stats).to_csv(OUTPUT / "beat_audit.csv", index=False)
    accepted = coverage[(coverage.max_gap_s == 3) & coverage.retained]
    shared = old.merge(
        accepted[["record", "minute", "label"]],
        on=["record", "minute", "label"],
        validate="one_to_one",
    )
    predictions, scores = [], []
    for name, folder in [("original", Path("cache")), ("published_rr", CACHE)]:
        windows = []
        for record, part in shared.groupby("record", sort=False):
            signals = np.load(folder / f"{record}.npy")
            for minute in part.minute:
                windows.append(signals[:, (minute - 2) * 240 : (minute + 3) * 240])
        inputs = to_spectrogram(torch.tensor(np.stack(windows)))
        labels = torch.tensor(shared.label.to_numpy(), dtype=torch.float32)
        result = shared.copy()
        result["model"] = name
        for fold in sorted(result.fold.unique()):
            test = np.flatnonzero(result.fold == fold)
            train = np.flatnonzero(result.fold != fold)
            result.loc[test, "probability"] = predict_cnn(
                inputs, labels, train, test, settings, spectral_network
            )
            scores.append(
                dict(model=name, fold=int(fold), **metrics(result.iloc[test]))
            )
            print(name, "fold", int(fold), flush=True)
        predictions.append(result)
        scores.append(dict(model=name, fold="pooled", **metrics(result)))
    pd.concat(predictions).to_csv(OUTPUT / "predictions.csv", index=False)
    pd.DataFrame(scores).to_csv(OUTPUT / "metrics.csv", index=False)
    old[["record", "minute", "label"]].assign(original=True).merge(
        accepted[["record", "minute", "label"]].assign(published=True),
        on=["record", "minute", "label"],
        how="outer",
    ).to_csv(OUTPUT / "window_overlap.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
