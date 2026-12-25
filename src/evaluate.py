from pathlib import Path
import argparse

import pandas as pd
import wfdb
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score


def metrics(rows: pd.DataFrame) -> dict:
    return dict(
        minutes=len(rows),
        records=rows.record.nunique(),
        groups=rows.group.nunique(),
        prevalence=rows.label.mean(),
        AP=average_precision_score(rows.label, rows.probability),
        AUROC=roc_auc_score(rows.label, rows.probability),
    )


def check_labels(folder: Path) -> list[str]:
    answers = {}
    for line in (folder / "answers.txt").read_text().splitlines():
        fields = line.split()
        if len(fields) == 1 and fields[0].startswith("x"):
            record = fields[0]
            answers[record] = {}
        elif len(fields) == 2 and fields[0].isdigit():
            for offset, symbol in enumerate(fields[1]):
                answers[record][60 * int(fields[0]) + offset] = symbol
    notes = []
    for record in ("x01", "x04"):
        path = str(folder / record)
        ann = wfdb.rdann(path, "apn")
        fs = wfdb.rdheader(path).fs
        labels = dict(zip(ann.sample // (60 * fs), ann.symbol))
        reference = answers[record]
        differences = sum(
            labels.get(m) != reference.get(m) for m in labels.keys() | reference.keys()
        )
        notes.append(
            f"{record}: {len(labels)} APN minutes, {len(reference)} challenge minutes, {differences} differences including missing minutes."
        )
    return notes


def evaluate(verify_labels: bool = False) -> None:
    output = Path("results")
    rows = pd.read_csv(output / "predictions.csv")
    scores = []
    for model, subset in rows.groupby("model"):
        for fold, part in subset.groupby("fold"):
            scores.append(dict(model=model, fold=int(fold), **metrics(part)))
        scores.append(dict(model=model, fold="pooled", **metrics(subset)))
    table = pd.DataFrame(scores)
    table.to_csv(output / "metrics.csv", index=False)
    if verify_labels:
        folder = Path(
            yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))[
                "data"
            ]
        )
        print(*check_labels(folder), sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize the baseline scores.")
    parser.add_argument("--check-labels", action="store_true", help="Compare APN annotations with the downloaded challenge answers.")
    evaluate(parser.parse_args().check_labels)
