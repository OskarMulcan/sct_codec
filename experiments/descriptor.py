"""Co-authored with Claude Opus 5.5"""

import platform
import sys
from datetime import datetime

import numpy as np

from experiments import config


def describe(experiment: str, rows: int, started: datetime, finished: datetime) -> dict:
    return {
        "experiment": experiment,
        "started": started.isoformat(timespec="seconds"),
        "finished": finished.isoformat(timespec="seconds"),
        "wall_seconds": round((finished - started).total_seconds(), 1),
        "rows": rows,
        "frames_per_seed": config.FRAMES_PER_SEED,
        "clip_seconds": config.CLIP_SECONDS,
        "command": " ".join(sys.argv),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }
