""" Co-authored with Claude Opus 5.5

    Runs the experiments and writes one timestamped CSV (plus run metadata) per experiment.
    python -m experiments.run           every experiment
    python -m experiments.run C         every experiment of group B, C or D
    python -m experiments.run D1        one experiment
    python -m experiments.run A         only the implementation checks (test group A)

Run from the repository root. Each row is one grid point from config.GRIDS plus the measured columns.
Every run first runs test group A (A1-A7) and writes results/A/A_<timestamp>.csv with the same timestamp
as the experiment files; if any check fails, no experiment is run.
"""
import argparse
from datetime import datetime

import pytest

from experiments import config, descriptor, group_b, group_c, group_d, results_io

EXPERIMENTS = {**group_b.EXPERIMENTS, **group_c.EXPERIMENTS, **group_d.EXPERIMENTS}


def select(target: str, names: list[str]) -> list[str]:
    """The names picked by 'all', a group letter (B, C, D) or one name such as B1."""
    if target == "all":
        return list(names)
    if target in names:
        return [target]
    chosen = [name for name in names if name[0] == target]
    if not chosen:
        raise ValueError(f"unknown target '{target}', expected 'all', B, C, D or one of {list(names)}")
    return chosen


def verify() -> None:
    """Runs test group A and stops the program if any check fails, so results only come from a verified codec."""
    code = pytest.main(["-q", "-m", "verification", "--verification-report", "tests"])
    if code != pytest.ExitCode.OK:
        raise SystemExit(f"test group A failed (pytest exit code {int(code)}); no experiment was run")


def run_experiment(experiment: str, points: list[dict]) -> list[dict]:
    function = EXPERIMENTS[experiment]
    rows = []
    for index, point in enumerate(points, 1):
        rows.append({**point, **function(point)})
        print(f"\r  {experiment} {index}/{len(points)}", end="", flush=True)
    print()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the experiments of groups B, C and D")
    parser.add_argument("target", nargs="?", default="all", help="'all' (default), A, B, C, D, or an experiment id such as B1")
    args = parser.parse_args()
    if args.target == "A":
        verify()
        return
    try:
        chosen = select(args.target, list(EXPERIMENTS))
    except ValueError as error:
        parser.error(str(error))

    verify()
    for experiment in chosen:
        points = config.GRIDS[experiment]
        if not points:
            print(f"{experiment}: skipped, no grid points (no clips in {config.AUDIO}/?)")
            continue
        print(f"{experiment}: {len(points)} points", flush=True)
        started = datetime.now()
        try:
            rows = run_experiment(experiment, points)
        except RuntimeError as error:
            print(f"\n{experiment}: skipped, {error}")
            continue
        finished = datetime.now()
        path = results_io.result_path(experiment)
        meta = descriptor.describe(experiment, len(rows), started, finished)
        results_io.write_rows(path, rows, meta)
        print(f"{experiment}: {len(rows)} rows -> {path} ({meta['wall_seconds']} s)")


if __name__ == "__main__":
    main()
