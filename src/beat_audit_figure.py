"""Compare machine beat marks and an independent detector on selected ECG excerpts."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from wfdb.processing import xqrs_detect
import wfdb
import yaml
from pathlib import Path

from beat_symbol_audit import OUTPUT, refine_peaks
from literature_filter import local_rr_mask


def run():
    data = Path(yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))["data"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), layout="constrained")
    notes = []
    for axis, record in zip(axes, ("b05", "a04", "x25")):
        path = str(data / record)
        raw = wfdb.rdrecord(path, channels=[0]).p_signal[:, 0]
        ecg = sosfiltfilt(butter(3, [.5, 40], fs=100, btype="bandpass", output="sos"), raw)
        ann = wfdb.rdann(path, "qrs")
        symbols = np.asarray(ann.symbol)
        kept = refine_peaks(ecg, ann.sample[symbols == "N"])
        bars = refine_peaks(ecg, ann.sample[symbols == "|"])
        if record == "b05":
            center = bars[bars > 6000][0]
            reason = "First artifact mark after minute 1"
        elif record == "a04":
            rr = np.diff(kept) / 100
            strict = kept[1:][local_rr_mask(rr)]
            nearby = strict[(strict >= 95 * 6000) & (strict < 100 * 6000)]
            gap = np.argmax(np.diff(nearby))
            center = (nearby[gap] + nearby[gap + 1]) // 2
            reason = "Largest gap after strict rejection in minute 97's context"
        else:
            center = 180 * 100
            reason = "Inside the previously documented 160–199 s gap"
        left, right = center - 600, center + 600
        xstart, xend = max(0, left - 3000), min(len(raw), right + 3000)
        independent = xstart + xqrs_detect(raw[xstart:xend], fs=100, verbose=False)
        def shown(peaks):
            return peaks[(peaks >= left) & (peaks < right)]
        beats, removed, alternative = map(shown, (kept, bars, independent))
        axis.plot(np.arange(left, right) / 100, ecg[left:right], lw=.8, color="#394957")
        axis.scatter(beats / 100, ecg[beats], s=21, facecolors="none", edgecolors="#21658c", label="Published beat (refined)")
        axis.scatter(removed / 100, ecg[removed], marker="x", s=50, color="#b44328", label="Excluded artifact mark")
        axis.scatter(alternative / 100, np.full(len(alternative), .05), marker="|", s=70,
                     color="#008269", transform=axis.get_xaxis_transform(), label="Independent XQRS")
        matches = sum(np.any(np.abs(beats - other) <= 10) for other in alternative)
        notes.append(dict(record=record, start_s=left/100, end_s=right/100, published_beats=len(beats),
                          artifact_marks=len(removed), xqrs=len(alternative), xqrs_matched_100ms=matches))
        axis.set(title=f"{record}  |  {reason}", ylabel="ECG (mV)", xlabel="Seconds from recording start")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper left", fontsize=8, ncol=3, frameon=False)
    fig.savefig(OUTPUT / "beat_audit.png", dpi=170)
    plt.close(fig)
    pd.DataFrame(notes).to_csv(OUTPUT / "audit_excerpts.csv", index=False)
    print(pd.DataFrame(notes).to_string(index=False))


if __name__ == "__main__":
    run()
