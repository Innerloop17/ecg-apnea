"""Compare the benchmark EDR with synchronized respiratory channels."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt
import wfdb
import yaml

RECORDS = ("a01", "a02", "a03", "a04", "b01", "c01", "c02", "c03")
REFERENCES = ("Resp C", "Resp A", "Resp N")
OUTPUT = Path("experiments/17_edr_validation")
FS = 4
SAMPLES = 60 * FS
BAND = (0.08, 0.50)
FILTER = butter(2, BAND, fs=FS, btype="bandpass", output="sos")
LAGS = np.arange(-2 * FS, 2 * FS + 1)
FREQUENCIES = np.fft.rfftfreq(SAMPLES, 1 / FS)
IN_BAND = (FREQUENCIES >= BAND[0]) & (FREQUENCIES <= BAND[1])


def dominant_rate(band_signal):
    spectrum = np.abs(np.fft.rfft(band_signal * np.hanning(SAMPLES)))
    return 60 * FREQUENCIES[IN_BAND][np.argmax(spectrum[IN_BAND])]


def agreement(edr, reference):
    if not (np.isfinite(edr).all() and np.isfinite(reference).all()):
        return {}
    if np.ptp(edr) == 0 or np.ptp(reference) == 0:
        return {}
    edr = sosfiltfilt(FILTER, edr)
    reference = sosfiltfilt(FILTER, reference)
    offset = int(LAGS[-1])
    center = reference[offset:-offset]
    correlations = [
        np.corrcoef(edr[offset + lag : SAMPLES - offset + lag], center)[0, 1]
        for lag in LAGS
    ]
    peak = np.nanargmax(np.abs(correlations))
    edr_rate, reference_rate = map(dominant_rate, (edr, reference))
    return dict(
        r=np.corrcoef(edr, reference)[0, 1],
        best_abs_r=np.abs(correlations[peak]),
        edr_lag_s=LAGS[peak] / FS,
        edr_rate=edr_rate,
        reference_rate=reference_rate,
        rate_error=abs(edr_rate - reference_rate),
    )


def compare_record(data, record):
    edr = np.load(Path("cache") / f"{record}.npy")[1]
    measured = wfdb.rdrecord(str(data / f"{record}r"), channel_names=list(REFERENCES))
    respiration = resample_poly(measured.p_signal, FS, int(measured.fs), axis=0)
    annotations = wfdb.rdann(str(data / record), "apn")
    ecg_header = wfdb.rdheader(str(data / record))
    labels = dict(zip(annotations.sample // int(60 * ecg_header.fs), annotations.symbol))

    rows = []
    for minute in range(min(len(edr), len(respiration)) // SAMPLES):
        window = slice(minute * SAMPLES, (minute + 1) * SAMPLES)
        for channel, reference in enumerate(REFERENCES):
            rows.append(dict(
                record=record, minute=minute, label=labels.get(minute, ""),
                reference=reference, **agreement(edr[window], respiration[window, channel]),
            ))
    return rows, edr, respiration


def summarize(rows, keys):
    return rows.groupby(keys, sort=False).agg(
        minutes=("minute", "size"),
        scored=("r", "count"),
        coverage=("valid", "mean"),
        median_r=("r", "median"),
        median_abs_r=("abs_r", "median"),
        median_best_abs_r=("best_abs_r", "median"),
        median_abs_rate_error_bpm=("rate_error", "median"),
        within_2_bpm=("within_2_bpm", "mean"),
    ).reset_index()


def draw_summary(nights):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), layout="constrained")
    names = {"Resp C": "Chest effort", "Resp A": "Abdominal effort", "Resp N": "Airflow"}
    colors = ("#0072B2", "#D55E00", "#009E73")
    for reference, color in zip(REFERENCES, colors):
        part = nights[nights.reference == reference]
        axes[0].plot(part.record, part.median_abs_r, "o-", color=color, label=names[reference])
        axes[1].plot(part.record, 100 * part.within_2_bpm, "o-", color=color)
    axes[0].set(ylabel="Median absolute correlation at zero lag", ylim=(0, 1))
    axes[1].set(ylabel="Dominant frequencies within 2 breaths/min (%)", ylim=(0, 100))
    axes[0].legend(frameon=False, loc="best")
    for axis in axes:
        axis.set(xlabel="Recording")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(OUTPUT / "agreement_by_record.png", dpi=180)
    plt.close(fig)


def draw_example(rows, edr, respiration):
    normal = rows[(rows.record == "a01") & (rows.label == "N")]
    complete = normal.groupby("minute").valid.transform("all")
    chest = normal[complete & (normal.reference == "Resp C")]
    example = chest.loc[(chest.abs_r - chest.abs_r.median()).abs().idxmin()]
    minute = int(example.minute)
    window = slice(minute * SAMPLES, (minute + 1) * SAMPLES)
    signals = {
        "EDR": edr[window],
        "Chest effort": respiration[window, 0],
        "Abdominal effort": respiration[window, 1],
        "Airflow": respiration[window, 2],
    }
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8, 5), layout="constrained")
    for axis, (label, signal) in zip(axes, signals.items()):
        filtered = sosfiltfilt(FILTER, signal)
        standardized = (filtered - filtered.mean()) / filtered.std()
        axis.plot(np.arange(SAMPLES) / FS, standardized, color="#214761", lw=1.1)
        axis.set(ylabel=label)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_title(f"a01, minute {minute} (N) · typical chest agreement on complete N minutes")
    fig.supylabel("Standardized amplitude")
    axes[-1].set(xlabel="Seconds within the minute (no time shift or polarity flip)")
    fig.savefig(OUTPUT / "aligned_example.png", dpi=180)
    plt.close(fig)


def run():
    data = Path(yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))["data"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = {record: compare_record(data, record) for record in RECORDS}
    rows = pd.DataFrame([row for result, _, _ in records.values() for row in result])
    rows["valid"] = rows.r.notna()
    rows["abs_r"] = rows.r.abs()
    rows["within_2_bpm"] = np.where(rows.valid, rows.rate_error <= 2.00001, np.nan)
    rows.to_csv(OUTPUT / "minute_agreement.csv", index=False)
    nights = summarize(rows, ["record", "reference"])
    nights.to_csv(OUTPUT / "by_record.csv", index=False)
    summarize(rows[rows.label.isin(("A", "N"))], ["record", "reference", "label"]).to_csv(
        OUTPUT / "by_record_and_label.csv", index=False
    )
    metrics = ["coverage", "median_r", "median_abs_r", "median_best_abs_r",
               "median_abs_rate_error_bpm", "within_2_bpm"]
    print(nights.groupby("reference")[metrics].median().round(3).to_string())
    draw_summary(nights)
    draw_example(rows, *records["a01"][1:])


if __name__ == "__main__":
    plt.switch_backend("Agg")
    run()

