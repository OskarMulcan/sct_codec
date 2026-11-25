"""Co-authored with Claude Opus 5.5"""

import csv
import json
import math
import os
from datetime import datetime
from pathlib import Path

# SCT_RESULTS points a run at another folder (e.g. results_alt) without touching results/
RESULTS = Path(os.environ.get("SCT_RESULTS", "results"))
# one timestamp per run of the harness, shared by every file the run writes; no colons, so it is a safe file name
STAMP = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def result_path(experiment: str, root: Path = RESULTS) -> Path:
    return root / experiment / f"{experiment}_{STAMP}.csv"


def write_rows(path: Path, rows: list[dict], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def load_rows(path: Path) -> list[dict]:
    """Rows with values parsed back: int, then float, True/False as bool; an empty cell is None, anything else stays text."""
    with open(path, newline="") as file:
        return [{key: _parse(value) for key, value in row.items()} for row in csv.DictReader(file)]


def latest(experiment: str, root: Path = RESULTS) -> Path:
    """Newest result file of an experiment; timestamps in the names sort in time order."""
    files = sorted((root / experiment).glob(f"{experiment}_*.csv"))
    if not files:
        raise FileNotFoundError(f"no results for {experiment} in {root / experiment}")
    return files[-1]


def _parse(value: str) -> int | float | str | None:
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        number = float(value)
    except ValueError:
        return value
    return number if not math.isnan(number) else float("nan")
