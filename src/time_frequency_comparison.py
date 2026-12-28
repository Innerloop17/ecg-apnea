"""Compare STFT, Morlet CWT and their channel-wise fusion on the same cohort."""

from pathlib import Path

import torch
from torch.nn import functional as F

from experiments import spectral_network
from gpu_training_budget import DEVICE, context_windows, run_model
from literature_filter import to_spectrogram
from model_extensions import inputs

OUTPUT = Path("experiments/14_stft_cwt_fusion")
FRAME = 128
HOP = 32
SAMPLE_RATE = 4
FREQUENCIES = torch.arange(1, 17) * (SAMPLE_RATE / FRAME)
PAD = 3 * FRAME
FFT_SIZE = 4096
BANDWIDTH = 1.5


def morlet_spectrum(device):
    scales = SAMPLE_RATE / FREQUENCIES.to(device)
    time = torch.arange(-PAD, PAD + 1, device=device) / scales[:, None]
    envelope = (-time.square() / BANDWIDTH).exp()
    wavelet = torch.polar(envelope, 2 * torch.pi * time)
    normalization = (torch.pi * BANDWIDTH * scales).sqrt()
    return torch.fft.fft(wavelet / normalization[:, None], n=FFT_SIZE)


def cwt_map(windows, filters):
    # Center every input, and reflect only samples already in the window.
    centered = windows - windows.mean(dim=-1, keepdim=True)
    padded = F.pad(centered, (PAD, PAD), mode="reflect")
    spectrum = torch.fft.fft(padded, n=FFT_SIZE)
    convolution = torch.fft.ifft(spectrum.unsqueeze(-2) * filters)
    # Remove the reflection and kernel delays, then sample the STFT frame centers.
    first = 2 * PAD + FRAME // 2
    stop = 2 * PAD + windows.shape[-1] - FRAME // 2 + 1
    coefficients = convolution[..., first:stop:HOP]
    log_power = 10 * coefficients.abs().square().clamp_min(1e-10).log10()
    edr = log_power[:, 1]
    edr -= edr.mean(dim=(1, 2), keepdim=True)
    return log_power


def run():
    print(f"{torch.__version__} | {torch.cuda.get_device_name(DEVICE)}", flush=True)
    settings, baseline = inputs()
    cohort = baseline[["record", "minute", "group", "fold", "label"]]
    series = context_windows(cohort)
    stft = to_spectrogram(series).to(DEVICE)
    filters = morlet_spectrum(DEVICE)
    cwt = torch.cat([cwt_map(batch.to(DEVICE), filters) for batch in series.split(64)])
    labels = torch.tensor(cohort.label.to_numpy(), dtype=torch.float32, device=DEVICE)
    print(f"Prepared STFT and CWT: {tuple(stft.shape)} and {tuple(cwt.shape)}", flush=True)
    for name, features in (
        ("stft", stft),
        ("cwt", cwt),
        ("fusion", torch.cat([stft, cwt], dim=1)),
    ):
        run_model(
            name, features, labels, cohort, settings, spectral_network,
            output=OUTPUT, epochs=(10,),
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
