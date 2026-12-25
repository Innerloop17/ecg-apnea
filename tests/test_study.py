"""Synthetic checks of the central label, sample bounds, gaps and CNN output.

>>> channels = np.zeros((2, 1440))
>>> list(eligible_windows([18000], ["A"], 100, 36000, channels))
[(3, 1, 240)]
>>> list(eligible_windows([12000, 18000], ["N", "A"], 100, 35999, channels))
[(2, 0, 0)]
>>> channels[:, 250] = np.nan
>>> list(eligible_windows([12000], ["A"], 100, 30000, channels))
[]
>>> tuple(network(2)(torch.zeros(3, 2, 1200)).shape)
(3,)
"""

import numpy as np
import torch

from preprocess import eligible_windows
from train import network
