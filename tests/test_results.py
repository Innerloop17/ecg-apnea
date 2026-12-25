"""Checks on the real study outputs (run after training).

>>> from pathlib import Path
>>> if not Path("results/predictions.csv").exists():
...     pytest.skip("Run training to check real folds")
>>> rows = pd.read_csv("results/predictions.csv")
>>> int(rows.groupby("group").fold.nunique().max())
1
>>> rows.groupby("fold").label.nunique().tolist()
[2, 2, 2, 2, 2]
>>> counts = rows.groupby(["record", "minute", "fold", "label"]).model.nunique()
>>> (int(counts.min()), int(counts.max()), len(counts))
(2, 2, 29450)
"""

import pandas as pd
import pytest
