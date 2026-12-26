"""Describe the original cohort, then compare five paired held-out predictions."""

from pathlib import Path
import numpy as np
import pandas as pd
import wfdb
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate import metrics
from experiments import ROOT, NAMES, MODELS

AUDIT = ROOT / "analysis_coverage_and_errors"
SUMMARY = ROOT / "analysis_model_comparison"
KEYS = ["record", "minute", "group", "fold", "label"]


def annotated_minutes(folder: Path, record: str, radius: int = 2) -> pd.DataFrame:
    path = str(folder / record)
    header = wfdb.rdheader(path)
    ann = wfdb.rdann(path, "apn")
    labels = pd.Series(ann.symbol, index=ann.sample // (60 * header.fs))
    complete = (labels.index >= radius) & (
        (labels.index + radius + 1) * 60 * header.fs <= header.sig_len
    )
    minute = labels.index[complete]
    before = labels.reindex(minute - 1).to_numpy()
    after = labels.reindex(minute + 1).to_numpy()
    center = labels.loc[minute].to_numpy()
    return pd.DataFrame(
        dict(
            record=record,
            minute=minute,
            label=(center == "A").astype(int),
            transition=(before != center) | (after != center),
        )
    )


def paired_intervals(wide: pd.DataFrame) -> pd.DataFrame:
    # Each draw resamples whole inferred participants, identically for all models.
    groups, codes = np.unique(wide.index.get_level_values("group"), return_inverse=True)
    truth = wide.index.get_level_values("label").to_numpy()
    rng = np.random.default_rng(42)
    pairs = [(1, 0), (1, 2), (3, 1), (3, 4), (4, 2)]
    results = []
    for metric, score in [("AP", average_precision_score), ("AUROC", roc_auc_score)]:
        observed = [score(truth, wide[m]) for m in MODELS]
        deltas = []
        for _ in range(500):
            weights = rng.multinomial(
                len(groups), np.full(len(groups), 1 / len(groups))
            )[codes]
            values = [score(truth, wide[m], sample_weight=weights) for m in MODELS]
            deltas.append([values[i] - values[j] for i, j in pairs])
        limits = np.percentile(deltas, [2.5, 97.5], axis=0)
        for column, (i, j) in enumerate(pairs):
            results.append(
                (
                    MODELS[i],
                    MODELS[j],
                    metric,
                    observed[i] - observed[j],
                    *limits[:, column],
                )
            )
    return pd.DataFrame(
        results, columns=["model", "reference", "metric", "difference", "low", "high"]
    )


def run() -> None:
    for folder in (AUDIT, SUMMARY):
        folder.mkdir(parents=True, exist_ok=True)
    settings = yaml.safe_load(
        Path("configs/study.yaml").read_text(encoding="utf-8-sig")
    )
    all_rows = pd.concat(
        [pd.read_csv(ROOT / name / "predictions.csv") for name in NAMES]
    )
    wide = all_rows.pivot(index=KEYS, columns="model", values="probability")
    truth = pd.concat(
        [annotated_minutes(Path(settings["data"]), r) for r in all_rows.record.unique()]
    )
    used = wide.reset_index()[["record", "minute", "label"]].assign(used=True)
    truth = truth.merge(
        used, how="left", validate="one_to_one", on=["record", "minute", "label"]
    )
    truth["used"] = truth.used.eq(True)
    coverage = truth.groupby(["record", "label"]).used.agg(["size", "sum", "mean"])
    coverage.columns = ["available", "used", "fraction"]
    coverage.to_csv(AUDIT / "coverage.csv")
    scored = all_rows.merge(
        truth[["record", "minute", "label", "transition"]],
        on=["record", "minute", "label"],
        validate="many_to_one",
    )
    strata = [
        dict(model=m, transition=t, **metrics(part))
        for (m, t), part in scored.groupby(["model", "transition"])
    ]
    pd.DataFrame(strata).to_csv(AUDIT / "transitions.csv", index=False)
    paired_intervals(wide).to_csv(SUMMARY / "paired_intervals.csv", index=False)
    pooled = [
        dict(experiment=name, model=m, **metrics(all_rows[all_rows.model == m]))
        for name, m in zip(NAMES, MODELS)
    ]
    pd.DataFrame(pooled).to_csv(SUMMARY / "comparison.csv", index=False)


if __name__ == "__main__":
    run()
