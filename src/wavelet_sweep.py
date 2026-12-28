"""Compare the continuous PyWavelets families using the benchmark's CWT grid."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments import spectral_network
from gpu_training_budget import DEVICE, context_windows, run_model
from model_extensions import inputs
from time_frequency_comparison import FFT_SIZE, FREQUENCIES, PAD, SAMPLE_RATE, cwt_map

OUTPUT = Path("experiments/15_wavelet_sweep")
WAVELETS = (
    "cmor0.5-1.0", "cmor1.5-1.0", "cmor2.5-1.0", "morl", "mexh",
    *(f"gaus{order}" for order in range(1, 9)),
    *(f"cgau{order}" for order in range(1, 9)),
    "shan1.0-1.0", "fbsp1-1.0-1.0", "fbsp2-1.0-1.0", "fbsp3-1.0-1.0",
)
REUSED_MORLET = "cmor1.5-1.0"
SHANNON_ALIAS = "fbsp1-1.0-1.0"


def wavelet_spectrum(name, device):
    import pywt

    wavelet = pywt.ContinuousWavelet(name)
    mother, grid = wavelet.wavefun(level=12)
    if wavelet.center_frequency is None:
        # Locate the peak on a finely sampled spectrum of the mother wavelet.
        bins = np.fft.fftfreq(2**16, d=grid[1] - grid[0])
        center = abs(bins[np.abs(np.fft.fft(mother, n=len(bins))).argmax()])
    else:
        # Shannon has a flat passband, so the declared center is better defined.
        center = wavelet.center_frequency

    scales = center * SAMPLE_RATE / FREQUENCIES.numpy()
    time = -np.arange(-PAD, PAD + 1) / scales[:, None]
    kernels = np.interp(time, grid, mother, left=0, right=0).conj()
    kernels /= np.sqrt(scales[:, None])
    filters = torch.as_tensor(kernels, device=device, dtype=torch.complex64)
    return torch.fft.fft(filters, n=FFT_SIZE)


def run(names, resume):
    import pywt

    print(f"{torch.__version__} | PyWavelets {pywt.__version__} | "
          f"{torch.cuda.get_device_name(DEVICE)}", flush=True)
    settings, baseline = inputs()
    cohort = baseline[["record", "minute", "group", "fold", "label"]]
    series = context_windows(cohort).to(DEVICE)
    labels = torch.tensor(cohort.label.to_numpy(), dtype=torch.float32, device=DEVICE)
    trainable = [name for name in names if name not in (REUSED_MORLET, SHANNON_ALIAS)]
    for index, name in enumerate(trainable, 1):
        if resume and (OUTPUT / name / "metrics.csv").exists():
            print(f"Already completed: {name}", flush=True)
            continue
        filters = wavelet_spectrum(name, DEVICE)
        maps = torch.cat([cwt_map(batch, filters) for batch in series.split(64)])
        print(f"Wavelet {index}/{len(trainable)}: {name}", flush=True)
        run_model(name, maps, labels, cohort, settings, spectral_network,
                  output=OUTPUT, epochs=(10,))
        del maps


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wavelets", nargs="+", choices=WAVELETS, default=WAVELETS)
    parser.add_argument("--resume", action="store_true", help="Skip completed wavelets.")
    args = parser.parse_args()
    run(args.wavelets, args.resume)
