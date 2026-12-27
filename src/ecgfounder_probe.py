"""Evaluate frozen single-lead ECGFounder embeddings with a linear probe."""

import importlib.util
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, resample_poly, sosfiltfilt
import torch
from torch import nn
import wfdb

from model_extensions import inputs, save_scores
from train import predict_cnn

OUTPUT = Path("experiments/12_ecgfounder_linear_probe")
MODEL = Path("cache/ecgfounder")
EMBEDDINGS = MODEL / "minute_center_10s"
OFFSETS = np.arange(-2, 3)


def encoder(device):
    spec = importlib.util.spec_from_file_location("ecgfounder_net1d", MODEL / "net1d.py")
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    # The checkpoint also stores the original validation score as a NumPy scalar.
    metadata = [
        (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float64")),
    ]
    with torch.serialization.safe_globals(metadata):
        checkpoint = torch.load(
            MODEL / "1_lead_ECGFounder.pth", map_location="cpu", weights_only=True
        )
    weights = checkpoint["state_dict"]
    model = source.Net1D(
        in_channels=1,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        n_classes=weights["dense.weight"].shape[0],
        use_bn=False,
        use_do=False,
        return_features=True,
    )
    model.load_state_dict(weights)
    return model.eval().to(device)


def prepare_clips(data, minutes):
    waveform = data.p_signal[:, 0]
    starts = minutes * 60 * int(data.fs) + 25 * int(data.fs)
    clips = waveform[starts[:, None] + np.arange(10 * int(data.fs))]
    bandpass = butter(4, [0.67, 40], btype="bandpass", fs=data.fs, output="sos")
    clips = sosfiltfilt(bandpass, clips, axis=1)
    clips -= median_filter(clips, size=(1, int(0.4 * data.fs) + 1), mode="constant")
    clips = resample_poly(clips, 500, int(data.fs), axis=1)
    clips -= clips.mean(axis=1, keepdims=True)
    clips /= clips.std(axis=1, keepdims=True) + 1e-8
    return torch.from_numpy(clips.astype(np.float32)).unsqueeze(1)


@torch.inference_mode()
def extract(folder, baseline, model, device):
    EMBEDDINGS.mkdir(exist_ok=True)
    features = []
    for index, (record, part) in enumerate(baseline.groupby("record", sort=False), 1):
        context = part.minute.to_numpy()[:, None] + OFFSETS
        minutes = np.unique(context)
        path = EMBEDDINGS / f"{record}.npz"
        if path.exists():
            with np.load(path) as cached:
                cached_minutes = cached["minutes"]
                values = cached["values"]
        else:
            data = wfdb.rdrecord(str(folder / record), channels=[0])
            clips = prepare_clips(data, minutes)
            values = torch.cat(
                [model(batch.to(device))[1].cpu() for batch in clips.split(16)]
            ).numpy()
            cached_minutes = minutes
            temporary = path.with_suffix(".part.npz")
            np.savez(temporary, minutes=minutes, values=values)
            temporary.replace(path)
        # Exact minute lookup also keeps the order of the five context positions.
        rows = {minute: value for minute, value in zip(cached_minutes, values)}
        features.append(np.stack([rows[minute] for minute in context.ravel()]).reshape(
            len(part), len(OFFSETS), -1
        ))
        print(f"ECGFounder record {index}: {record}, {len(minutes)} clips", flush=True)
    return torch.from_numpy(np.concatenate(features)).transpose(1, 2).contiguous()


def linear_probe(channels):
    return nn.Sequential(nn.Flatten(), nn.Linear(channels * len(OFFSETS), 1), nn.Flatten(0))


def run():
    settings, baseline = inputs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.cuda.get_device_name() if device == "cuda" else "CPU", flush=True)
    model = encoder(device)
    features = extract(Path(settings["data"]), baseline, model, device)
    del model
    labels = torch.tensor(baseline.label.to_numpy(), dtype=torch.float32)
    rows = baseline.assign(model="ECGFounder-frozen-linear", probability=np.nan)
    for fold in sorted(rows.fold.unique()):
        train = np.flatnonzero(rows.fold != fold)
        test = np.flatnonzero(rows.fold == fold)
        rows.loc[test, "probability"] = predict_cnn(
            features, labels, train, test, settings, linear_probe
        )
        print(f"Finished ECGFounder fold {int(fold)}", flush=True)
    save_scores(OUTPUT, baseline, rows)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
