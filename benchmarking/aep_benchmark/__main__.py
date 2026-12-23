"""Command line of the AEP benchmark.

``python -m benchmarking.aep_benchmark <command>``:

- ``plan``: the cells and worker hours of a size (``small``, ``timing`` with one draw per site, or ``big``),
  and the draws that fit a wall-time budget;
- ``download``: fetch the open data and reanalysis the size needs;
- ``run``: run or resume a size;
- ``merge`` / ``tables``: write the tables of a study directory from its finished cells;
- ``run-cell``: run one cell by id into a study directory, keeping the methods' working files.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from benchmarking.aep_benchmark.cells import (
    CELL_COST_S,
    SMALL,
    TIMING,
    Settings,
    benchmark_cells,
    cost_hours,
    fit_draws,
)
from benchmarking.aep_benchmark.study import merge_study, run_cell, run_study, study_settings
from benchmarking.baselines.prepost_matrix.execute import download_sources, prefetch
from benchmarking.baselines.prepost_matrix.study import detail_dir

DEFAULT_WORKERS = 10
DEFAULT_WALL_DAYS = 10.0


def _settings(args: argparse.Namespace) -> Settings:
    if args.size == "small":
        return SMALL
    if args.size == "timing":
        return TIMING
    if args.draws:
        return Settings(draws=json.loads(args.draws))
    return fit_draws(wall_days=args.wall_days, workers=args.workers)


def main(argv: list[str] | None = None) -> None:
    """Run the command line."""
    parser = argparse.ArgumentParser(prog="python -m benchmarking.aep_benchmark", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "download", "run"):
        command = commands.add_parser(name)
        command.add_argument("--size", choices=("small", "timing", "big"), default="small")
        command.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
        command.add_argument("--wall-days", type=float, default=DEFAULT_WALL_DAYS)
        command.add_argument("--draws", help='draws per site as JSON, e.g. \'{"hot": 4, "pen": 4, "kel": 2}\'')
        if name == "run":
            command.add_argument("--root", type=Path)
            command.add_argument("--limit", type=int)
            command.add_argument("--retry-failed", action="store_true")
    for name in ("merge", "tables"):
        commands.add_parser(name).add_argument("study_dir", type=Path)
    one = commands.add_parser("run-cell")
    one.add_argument("study_dir", type=Path)
    one.add_argument("cell_id")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.command in ("merge", "tables"):
        print(merge_study(args.study_dir) / "summary.md")  # noqa: T201
        return
    if args.command == "run-cell":
        settings = study_settings(args.study_dir)
        (cell,) = [c for c in benchmark_cells(settings) if c.cell_id == args.cell_id]
        prefetch(detail_dir(args.study_dir), [cell])  # type: ignore[list-item]
        record = run_cell(args.study_dir, cell, settings=settings, keep_work=True)
        print(json.dumps({k: v for k, v in record.items() if k != "methods"}, indent=2, default=str))  # noqa: T201
        return
    settings = _settings(args)
    cells = benchmark_cells(settings)
    if args.command == "plan":
        hours = cost_hours(settings)
        print(f"draws {settings.draws}: {len(cells)} cells, {hours:.0f} worker hours at {CELL_COST_S}")  # noqa: T201
        print(f"{hours / args.workers / 24:.1f} days on {args.workers} workers")  # noqa: T201
        print(dict(Counter((c.site, c.mode, c.arm) for c in cells)))  # noqa: T201
    elif args.command == "download":
        download_sources(cells)  # type: ignore[arg-type]
    else:
        study = run_study(
            settings,
            size=args.size,
            root=args.root,
            workers=1 if args.size == "small" else args.workers,
            limit=args.limit,
            retry_failed=args.retry_failed,
        )
        print(study)  # noqa: T201


if __name__ == "__main__":
    main()
