"""Regression checks for filtering and the original experiment's unchanged cohort.

>>> rng = np.random.default_rng(42)
>>> rr = rng.uniform(0.3, 2.1, 200)
>>> masks = [local_rr_mask(rr, tolerance) for tolerance in (0.1, 0.2, 0.3)]
>>> bool((~masks[0] | masks[1]).all() and (~masks[1] | masks[2]).all())
True
>>> config = yaml.safe_load((OUTPUT / "settings.yaml").read_text(encoding="utf-8-sig"))
>>> len(config["policies"])
6

>>> if not (OUTPUT / "matched/local30_gap3/predictions.csv").exists():
...     pytest.skip("Finish the six-policy sweep first")
>>> baseline = pd.read_csv("experiments/07_cnn2d_relative_edr_power/predictions.csv")
>>> current = pd.read_csv(OUTPUT / "native/original/predictions.csv")
>>> keys = ["record", "minute", "label", "group", "fold"]
>>> pair = baseline.merge(current, on=keys, validate="one_to_one", suffixes=("_old", "_new"))
>>> len(pair)
29450
>>> bool(np.allclose(pair.probability_old, pair.probability_new, atol=1e-7, rtol=0))
True
>>> paired = pd.concat([pd.read_csv(OUTPUT / "matched" / p["name"] / "predictions.csv")
...                     for p in config["policies"]])
>>> aligned = paired.pivot(index=keys, columns="model", values="probability")
>>> aligned.shape[1], bool(aligned.notna().all().all())
(6, True)
>>> int(paired.groupby("group").fold.nunique().max())
1
"""

import numpy as np
import pandas as pd
import pytest
import yaml

from filter_sweep import OUTPUT
from literature_filter import local_rr_mask
