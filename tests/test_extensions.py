"""Check the frequency axis and the paired experiment outputs.

>>> t = torch.arange(1200) / 4
>>> tone = torch.sin(2 * torch.pi * 0.25 * t).reshape(1, 1, -1)
>>> image = spectral_map(tone)
>>> tuple(image.shape)
(1, 1, 16, 34)
>>> float((image.mean(dim=-1).argmax().item() + 1) * 4 / 128)
0.25
>>> tuple(spectral_network(1)(image).shape)
(1,)

>>> if not (ROOT / NAMES[-1] / "predictions.csv").exists():
...     pytest.skip("Run the five experiments first")
>>> rows = pd.concat([pd.read_csv(ROOT / name / "predictions.csv") for name in NAMES])
>>> paired = rows.pivot(index=KEYS, columns="model", values="probability")
>>> paired.shape, bool(paired.notna().all().all())
((29450, 5), True)
>>> bool(paired.apply(lambda column: column.between(0, 1).all()).all())
True
"""

import pandas as pd
import pytest
import torch

from audit import KEYS
from experiments import ROOT, NAMES, spectral_map, spectral_network
