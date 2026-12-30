"""Compare centered context and RR rejection on the same grouped folds."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
import torch
import yaml

from beat_symbol_audit import CACHE
from context_and_unfiltered_ecg import candidates, spectral_features
from experiments import spectral_network
from gpu_training_budget import DEVICE, fit_fold
from official_split_study import deterministic_setup, ranked

OUTPUT = Path("experiments/27_context_rr_factorial")
POLICIES = {"basic": "clean", "strict": "strict"}
CONTEXTS = (1, 3, 5)
SEEDS = (42, 123, 2026)
ALERT_BUDGET = 50


def determine_coverage(rows):
    flags = pd.DataFrame(False, index=rows.index,
                         columns=[f"{policy}_{length}" for policy in POLICIES for length in CONTEXTS])
    for record, part in rows.groupby("record", sort=False):
        bounds = np.load(CACHE / "clean" / f"{record}.npy", mmap_mode="r").shape[1]
        for policy, source in POLICIES.items():
            signal = np.load(CACHE / source / f"{record}.npy", mmap_mode="r")
            invalid = np.r_[0, (~np.isfinite(signal).all(axis=0)).cumsum()]
            for length in CONTEXTS:
                radius = length // 2
                start = (part.minute.to_numpy() - radius) * 240
                stop = start + length * 240
                inside = (start >= 0) & (stop <= bounds)
                flags.loc[part.index[inside], f"{policy}_{length}"] = (
                    invalid[start[inside]] == invalid[stop[inside]]
                )
    return flags


def make_windows(policy, record, minutes, radius):
    signal = np.load(CACHE / POLICIES[policy] / f"{record}.npy", mmap_mode="r")
    return np.stack([signal[:, (minute - radius) * 240 : (minute + radius + 1) * 240]
                     for minute in minutes])


def validation_cutoff(rows):
    scored = rows.dropna(subset="probability")
    fpr, recall, cutoffs = roc_curve(scored.label, scored.probability, drop_intermediate=False)
    false_alerts = np.rint(fpr * scored.label.eq(0).sum()).astype(int)
    within_budget = np.flatnonzero(false_alerts * 1000 <= ALERT_BUDGET * len(rows))
    best = within_budget[np.argmax(recall[within_budget])]
    return cutoffs[best], int(false_alerts[best])


def score_arm(rows, eligible, shared, policy, length):
    selected = rows.loc[eligible]
    maps = spectral_features(selected, length // 2,
                             lambda *args: make_windows(policy, *args)).to(DEVICE)
    labels = torch.tensor(selected.label.to_numpy(), device=DEVICE, dtype=torch.float32)
    folds = sorted(rows.fold.unique())
    parts, thresholds = [], []
    for test_fold, validation_fold in zip(folds, folds[1:] + folds[:1]):
        test = rows.fold.eq(test_fold)
        validate = rows.fold.eq(validation_fold)
        train = torch.as_tensor(np.flatnonzero((~(test | validate) & shared).loc[selected.index]),
                                device=DEVICE)
        evaluation = np.flatnonzero((test | validate).loc[selected.index])
        ensemble = []
        for seed in SEEDS:
            scores, _ = fit_fold(maps, labels, train, evaluation, {"seed": seed, "batch_size": 64},
                                 spectral_network, epochs=(3,))
            ensemble.append(scores[3])
        evaluated = rows.loc[test | validate].copy()
        evaluated["probability"] = pd.Series(np.mean(ensemble, axis=0), index=selected.index[evaluation])
        validation = evaluated[evaluated.fold.eq(validation_fold)]
        cutoff, fp = validation_cutoff(validation)
        held_out = evaluated[evaluated.fold.eq(test_fold)].assign(cutoff=cutoff)
        parts.append(held_out.assign(alert=held_out.probability.ge(cutoff)))
        thresholds.append(dict(policy=policy, context=length, test_fold=test_fold,
                               validation_fold=validation_fold, training_minutes=len(train),
                               validation_candidates=len(validation), validation_fp=fp, cutoff=cutoff))
        print(f"{policy}, {length} min, held-out fold {int(test_fold)}: {len(train)} training minutes",
              flush=True)
    return pd.concat(parts).sort_index(), thresholds


def summarize(rows, scope, policy, length):
    positive = rows.label.eq(1)
    scored = rows.probability.notna()
    ranking = ranked(rows.loc[scored])
    tp = int((rows.alert & positive).sum())
    fp = int((rows.alert & ~positive).sum())
    return dict(policy=policy, context=length, scope=scope, candidates=len(rows),
                scored=int(scored.sum()), positives=int(positive.sum()), **ranking,
                coverage=scored.mean(), tp=tp, fp=fp,
                unscored_a=int((positive & ~scored).sum()), fn_scored=int((scored & positive).sum()) - tp,
                all_a_flagged=tp / positive.sum(), false_alerts_per_1000=1000 * fp / len(rows))


def run():
    settings = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))
    data = Path(settings["data"])
    rows = candidates(data, radius=0)
    full_context = candidates(data, radius=2)[["record", "minute"]].assign(full_context=True)
    rows = rows.merge(full_context, on=["record", "minute"], how="left")
    rows["full_context"] = rows.full_context.eq(True)
    flags = determine_coverage(rows)
    rows["common"] = flags.all(axis=1)
    OUTPUT.mkdir(exist_ok=True)
    arms, thresholds, summary = [], [], []
    print(f"{len(rows)} candidates; {rows.common.sum()} scoreable by all six arms", flush=True)
    for policy in POLICIES:
        for length in CONTEXTS:
            arm, calibration = score_arm(rows, flags[f"{policy}_{length}"], rows.common, policy, length)
            arms.append(arm.assign(policy=policy, context=length))
            thresholds.extend(calibration)
            for scope, part in (("common", arm[arm.common]), ("all_candidates", arm),
                                ("full_five_minutes", arm[arm.full_context])):
                summary.append(summarize(part, scope, policy, length))
    pd.concat(arms).to_csv(OUTPUT / "predictions.csv.gz", index=False)
    pd.DataFrame(thresholds).to_csv(OUTPUT / "calibration.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(OUTPUT / "summary.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    deterministic_setup()
    run()
