from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve
import sys
import yaml

settings = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf-8-sig"))
folder = Path(settings["data"])
folder.mkdir(exist_ok=True)
records = sys.argv[1:] or [r for group in settings["groups"] for r in group.split()]


def download(name: str) -> None:
    target = folder / name
    if not target.exists():
        temporary = target.with_suffix(target.suffix + ".part")
        urlretrieve("https://physionet.org/files/apnea-ecg/1.0.0/" + name, temporary)
        temporary.replace(target)


with ThreadPoolExecutor(4) as pool:
    list(
        pool.map(
            download,
            [f"{r}.{ext}" for r in records for ext in ("hea", "dat", "apn", "qrs")],
        )
    )

urlretrieve(
    "https://physionet.org/files/challenge-2000/1.0.0/event-2-answers",
    folder / "answers.txt",
)
