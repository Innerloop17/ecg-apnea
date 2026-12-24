from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, sosfiltfilt


def eligible_windows(samples, symbols, fs, length, channels):
    for sample, symbol in zip(samples, symbols):
        minute = int(sample // (60 * fs))
        start = (minute - 2) * 240
        end = start + 1200
        complete = start >= 0 and (minute + 3) * 60 * fs <= length
        if (
            complete
            and symbol in ("A", "N")
            and np.isfinite(channels[:, start:end]).all()
        ):
            yield minute, int(symbol == "A"), start


def window_features(rr, times, amplitude, valid, start):
    inside = (times >= start) & (times < start + 300) & valid
    adjacent = inside[:-1] & inside[1:]
    differences = np.diff(rr)[adjacent]
    rmssd = np.sqrt(np.mean(differences ** 2)) if differences.size else np.nan
    return (
        np.median(rr[inside]),
        rr[inside].std(),
        rmssd,
        amplitude[inside].std(),
    )


def prepare(folder: Path, name: str) -> pd.DataFrame:
    path = str(folder / name)
    record = wfdb.rdrecord(path)
    labels = wfdb.rdann(path, "apn")
    fs = record.fs
    ecg = sosfiltfilt(
        butter(3, [0.5, 40], fs=fs, btype="bandpass", output="sos"),
        record.p_signal[:, 0],
    )
    # Refine the published QRS locations to the strongest nearby deflection.
    peaks = []
    for sample in wfdb.rdann(path, "qrs").sample:
        left = max(0, sample - 6)
        segment = ecg[left : sample + 7]
        peaks.append(left + np.argmax(np.abs(segment)))
    peaks = np.unique(peaks)
    peaks = peaks[peaks >= 12]
    rr = np.diff(peaks) / fs
    times = peaks[1:] / fs
    baseline = np.median(ecg[peaks[1:, None] - np.arange(7, 13)], axis=1)
    amplitude = ecg[peaks[1:]] - baseline
    valid = (rr >= 0.3) & (rr <= 2.0)
    grid = np.arange(0, len(ecg) / fs, 0.25)
    times_valid = times[valid]
    channels = np.stack(
        [
            np.interp(grid, times_valid, values[valid], left=np.nan, right=np.nan)
            for values in (rr, amplitude)
        ]
    ).astype("float32")
    for left, right in zip(times_valid[:-1], times_valid[1:]):
        if right - left > 3:
            channels[:, int(left * 4) + 1 : int(np.ceil(right * 4))] = np.nan

    Path("cache").mkdir(exist_ok=True)
    np.save(f"cache/{name}.npy", channels)
    rows = []
    for minute, label, start in eligible_windows(
        labels.sample, labels.symbol, fs, len(ecg), channels
    ):
        stats = window_features(rr, times, amplitude, valid, start / 4)
        rows.append((name, minute, label, *stats))
    print(
        name,
        fs,
        "Hz;",
        len(ecg) / fs,
        "seconds;",
        sum(~valid),
        "invalid RR;",
        len(rows),
        "windows",
    )
    if name in ("x01", "x04"):
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, figsize=(9, 6), constrained_layout=True)
        start = int(peaks[len(peaks) // 2])
        end = start + int(10 * fs)
        axes[0].plot(np.arange(start, end) / fs, ecg[start:end])
        shown = peaks[(peaks >= start) & (peaks < end)]
        axes[0].scatter(shown / fs, ecg[shown], color="red")
        axes[0].set(xlabel="Seconds", ylabel="ECG (mV)")
        for ax, trace, label in zip(axes[1:], channels, ("RR (s)", "EDR (mV)")):
            ax.plot(grid / 3600, trace, linewidth=0.4)
            ax.set(xlabel="Hours", ylabel=label)
        fig.savefig(f"cache/{name}.png")
        plt.close(fig)
    return pd.DataFrame(
        rows,
        columns=["record", "minute", "label", "median_rr", "sd_rr", "rmssd", "sd_edr"],
    )
