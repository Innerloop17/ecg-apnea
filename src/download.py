"""Download versioned PhysioNet inputs without tracking them in Git."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from urllib.request import urlopen

import yaml

APNEA_ECG = "https://physionet.org/files/apnea-ecg/1.0.0/"
DUBLIN = "https://physionet-open.s3.amazonaws.com/ucddb/1.0.0/"
ANSWERS = "https://physionet.org/files/challenge-2000/1.0.0/event-2-answers"
RESPIRATORY_RECORDS = ("a01", "a02", "a03", "a04", "b01", "c01", "c02", "c03")


def download(url: str, target: Path) -> None:
    if target.exists():
        return
    partial = target.with_name(target.name + ".part")
    with urlopen(url, timeout=60) as response, partial.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    partial.replace(target)


def download_files(base: str, folder: Path, names) -> None:
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(download, base + name, folder / name) for name in names]
        for job in jobs:
            job.result()


def dublin_records(index: Path) -> list[str]:
    return sorted({line.split(".")[0].split("_")[0] for line in index.read_text().splitlines()
                   if line.startswith("ucddb")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--respiration", action="store_true", help="Download the eight Apnea-ECG respiratory companions.")
    mode.add_argument("--dublin", action="store_true", help="Download Dublin PSG files, sleep stages and respiratory events.")
    parser.add_argument("records", nargs="*", help="Optional Apnea-ECG record IDs.")
    options = parser.parse_args()
    settings = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))
    folder = Path(settings["data"])

    if options.dublin:
        folder = Path("data/dublin")
        folder.mkdir(parents=True, exist_ok=True)
        index = folder / "RECORDS"
        download(DUBLIN + "RECORDS", index)
        records = dublin_records(index)
        filenames = [record + suffix for record in records
                     for suffix in (".rec", "_stage.txt", "_respevt.txt")]
        download_files(DUBLIN, folder, filenames)
    elif options.respiration:
        folder.mkdir(parents=True, exist_ok=True)
        files = [f"{record}r.{ext}" for record in RESPIRATORY_RECORDS for ext in ("hea", "dat")]
        download_files(APNEA_ECG, folder, files)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        records = options.records or [record for group in settings["groups"] for record in group.split()]
        files = [f"{record}.{ext}" for record in records for ext in ("hea", "dat", "apn", "qrs")]
        download_files(APNEA_ECG, folder, files)
        download(ANSWERS, folder / "answers.txt")


if __name__ == "__main__":
    main()
