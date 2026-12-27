"""Check the local RR filter against a direct implementation and gap boundaries.

>>> rng = np.random.default_rng(42)
>>> rr = rng.uniform(0.2, 2.4, 101)
>>> slow = []
>>> for index, value in enumerate(rr):
...     neighbours = rr[max(0, index-20):index+21].copy()
...     neighbours[index-max(0, index-20)] = np.nan
...     neighbours = neighbours[(neighbours >= 0.4) & (neighbours <= 2)]
...     mean = neighbours.mean()
...     slow.append(0.4 <= value <= 2 and abs(value-mean) <= 0.2*mean)
>>> np.array_equal(local_rr_mask(rr), slow)
True
>>> rr = np.full(81, 0.8)
>>> rr[40] = 1.6
>>> bool(local_rr_mask(rr)[40])
False
>>> bool(local_rr_mask(np.full(81, 0.8)).all())
True
>>> grid = np.arange(0, 5, 0.25)
>>> times = np.array([0., 1., 4.5])
>>> values = np.array([0.8, 0.8, 0.9])
>>> channels = resample(times, values, values, np.ones(3, dtype=bool), grid, 3)
>>> bool(np.isnan(channels[:, (grid > 1) & (grid < 4.5)]).all())
True
>>> bool(np.isfinite(channels[:, grid == 4.5]).all())
True
"""

import numpy as np

from literature_filter import local_rr_mask, resample
