"""Rebuild beat series without changing the historical signal caches (experiment 23)."""

from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
import yaml
from scipy.signal import butter, sosfiltfilt

from literature_filter import local_rr_mask

OUTPUT = Path("experiments/23_beat_annotation_audit")
CACHE = Path("cache/official_split")
POLICIES = ("legacy", "clean", "strict", "label_keep")


def refine_peaks(filtered, samples):
    offsets = np.arange(-6, 7)
    nearby = np.clip(samples[:, None] + offsets, 0, len(filtered) - 1)
    peaks = nearby[np.arange(len(samples)), np.abs(filtered[nearby]).argmax(axis=1)]
    return np.unique(peaks[peaks >= 12])


def beat_values(filtered, peaks):
    baseline = np.median(filtered[peaks[1:, None] - np.arange(7, 13)], axis=1)
    return peaks[1:] / 100, np.diff(peaks) / 100, filtered[peaks[1:]] - baseline


def series_from_beats(times, rr, edr, valid, grid):
    kept = times[valid]
    if not len(kept):
        return np.full((2, len(grid)), np.nan, dtype=np.float32)
    series = np.stack([np.interp(grid, kept, value[valid], left=np.nan, right=np.nan)
                       for value in (rr, edr)]).astype(np.float32)
    gaps = np.flatnonzero(np.diff(kept) > 3)
    starts = np.searchsorted(grid, kept[gaps], side="right")
    ends = np.searchsorted(grid, kept[gaps + 1])
    for start, end in zip(starts, ends):
        series[:, start:end] = np.nan
    return series


def coverage(series, minutes):
    invalid = np.r_[0, np.cumsum(~np.isfinite(series).all(axis=0))]
    return invalid[(minutes + 3) * 240] == invalid[(minutes - 2) * 240]


def prepare_record(data, record):
    path = str(data / record)
    ecg = wfdb.rdrecord(path, channels=[0]).p_signal[:, 0]
    filtered = sosfiltfilt(butter(3, [0.5, 40], fs=100, btype="bandpass", output="sos"), ecg)
    annotations = wfdb.rdann(path, "apn")
    symbols = np.asarray(annotations.symbol)
    labeled = np.isin(symbols, ["A", "N"])
    labeled_minutes = annotations.sample[labeled] // 6000
    complete = (labeled_minutes >= 2) & ((labeled_minutes + 3) * 6000 <= len(ecg))
    minutes = labeled_minutes[complete]
    rows = pd.DataFrame(dict(record=record, minute=minutes, label=(symbols[labeled][complete] == "A").astype(int)))
    rows["split"] = "test" if record.startswith("x") else "learn"

    qrs = wfdb.rdann(path, "qrs")
    beat_symbols = np.asarray(qrs.symbol)
    grid = np.arange(0, len(ecg) / 100, 0.25)
    audit = dict(record=record, qrs_entries=len(qrs.sample), artifact_marks=int((beat_symbols == "|").sum()),
                 annotated_minutes=len(labeled_minutes), complete_context=len(rows))
    for source in ("legacy", "clean"):
        samples = qrs.sample if source == "legacy" else qrs.sample[beat_symbols == "N"]
        peaks = refine_peaks(filtered, samples)
        times, rr, edr = beat_values(filtered, peaks)
        range_valid = (rr >= 0.3) & (rr <= 2.0)
        policies = {source: range_valid}
        audit[f"{source}_peaks"] = len(peaks)
        if source == "clean":
            strict = local_rr_mask(rr)
            # Assign an RR to the minute of its ending beat. A and N are not distinguished.
            has_label = np.isin(peaks[1:] // 6000, labeled_minutes)
            policies.update(strict=strict, label_keep=strict | has_label)
            audit.update(strict_rejected=int((~strict).sum()),
                         restored_rr=int((~strict & has_label).sum()),
                         strict_rejected_outside_labels=int((~strict & ~has_label).sum()),
                         restored_outside_range=int((~range_valid & has_label).sum()),
                         rr_longer_than_gap=int((rr > 3).sum()))
        for policy, valid in policies.items():
            series = series_from_beats(times, rr, edr, valid, grid)
            np.save(CACHE / policy / f"{record}.npy", series)
            rows[policy] = coverage(series, minutes)
            if policy == "legacy" and Path(f"cache/{record}.npy").exists():
                archived = np.load(f"cache/{record}.npy")
                audit["historical_cache_matches"] = np.allclose(archived, series, equal_nan=True)
    return rows, audit


def run():
    settings = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))
    data = Path(settings["data"])
    records = sorted(record for group in settings["groups"] for record in group.split())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for policy in POLICIES:
        (CACHE / policy).mkdir(parents=True, exist_ok=True)
    candidates, audit = [], []
    for record in records:
        rows, note = prepare_record(data, record)
        candidates.append(rows)
        audit.append(note)
        print(f"{record}: {note['artifact_marks']} artifact marks; {note['restored_rr']} RR restored", flush=True)
    rows = pd.concat(candidates, ignore_index=True)
    rows.to_csv(OUTPUT / "candidates.csv", index=False)
    pd.DataFrame(audit).to_csv(OUTPUT / "beat_audit.csv", index=False)
    rows.melt(id_vars=["split", "record", "minute", "label"], value_vars=POLICIES,
              var_name="policy", value_name="scored").groupby(["split", "policy", "label"]).scored.agg(
                  candidates="size", scored="sum", coverage="mean").to_csv(OUTPUT / "coverage.csv")


if __name__ == "__main__":
    run()
