"""The benchmark as a resumable study: cells run in parallel, one JSON record each.

A study is two sibling directories under the output root. ``aep_benchmark__<commit7>[-dirty]__<size>``
holds ``run_meta.json``, ``run.log``, ``cells/<cell_id>.json`` and the merged tables; its ``__detail``
sibling holds ``sources/`` and each cell's working files and stays where the study ran.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import shutil
import socket
import sys
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarking.aep_benchmark.cells import Cell, Settings, benchmark_cells
from benchmarking.aep_benchmark.execute import METHOD_DIRNAME, describe_cell, execute_cell
from benchmarking.aep_benchmark.tables import write_tables
from benchmarking.baselines.prepost_matrix.execute import prefetch
from benchmarking.baselines.prepost_matrix.study import (
    MAX_POOL_RESTARTS,
    _cell_log,
    _git,
    _init_worker,
    _log_to,
    _PeakRss,
    detail_dir,
    git_state,
    single_thread_env,
)
from benchmarking.campaigns.composed import output_root

logger = logging.getLogger(__name__)

STUDY_PREFIX = "aep_benchmark__"
RUN_META = "run_meta.json"
CELLS_DIRNAME = "cells"
CELL_LOG = "cell.log"

Execute = Callable[..., dict[str, Any]]


def study_dir_for(root: Path, *, commit: str, dirty: bool, size: str) -> Path:
    """Return the study directory of a ``size`` run from ``commit``."""
    return root / f"{STUDY_PREFIX}{commit}{'-dirty' if dirty else ''}__{size}"


def open_study(study_dir: Path, settings: Settings, *, size: str, commit: str, dirty: bool) -> None:
    """Create the study directory, or reopen it after checking it ran the same settings.

    :raises ValueError: if the directory's ``run_meta.json`` has other settings
    """
    meta_path = study_dir / RUN_META
    if meta_path.exists():
        recorded = json.loads(meta_path.read_text())["settings"]
        if recorded != settings.to_json():
            msg = f"{study_dir} ran other settings: {recorded} there, {settings.to_json()} here."
            raise ValueError(msg)
        return
    study_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "settings": settings.to_json(),
        "size": size,
        "commit": commit,
        "dirty": dirty,
        "host": socket.gethostname(),
        "platform": sys.platform,
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if dirty:
        (study_dir / "git_diff.patch").write_text(_git("diff", "HEAD", cwd=Path(__file__).resolve().parent))
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def study_settings(study_dir: Path) -> Settings:
    """Return the settings a study was run with."""
    return Settings.from_json(json.loads((study_dir / RUN_META).read_text())["settings"])


def record_path(study_dir: Path, cell: Cell) -> Path:
    """Return where ``cell``'s record is written."""
    return study_dir / CELLS_DIRNAME / f"{cell.cell_id}.json"


def read_cell(study_dir: Path, cell: Cell) -> dict[str, Any] | None:
    """Return ``cell``'s record, or ``None`` if it has not finished."""
    path = record_path(study_dir, cell)
    return json.loads(path.read_text()) if path.exists() else None


def run_cell(
    study_dir: Path, cell: Cell, *, settings: Settings, execute: Execute = execute_cell, keep_work: bool = False
) -> dict[str, Any]:
    """Run ``cell``, write its record last, and return it. Never raises.

    An exception is recorded as ``status="failed"`` with its traceback. The cell's logging goes to its
    own ``cell.log``; the methods' working files are removed unless ``keep_work``.
    """
    directory = detail_dir(study_dir) / CELLS_DIRNAME / cell.cell_id
    record_file = record_path(study_dir, cell)
    record_file.unlink(missing_ok=True)
    directory.mkdir(parents=True, exist_ok=True)
    record_file.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "cell_id": cell.cell_id,
        "draw_id": cell.draw_id,
        "site": cell.site,
        "seed_index": cell.seed_index,
        "mode": cell.mode,
        "upgrade": cell.upgrade,
        "months": cell.months,
        "arm": cell.arm,
    }
    with _cell_log(directory / CELL_LOG), _PeakRss() as rss:
        start = time.perf_counter()
        try:
            record |= describe_cell(cell, settings=settings)
            record |= execute(cell, detail_dir=detail_dir(study_dir), cell_dir=directory, settings=settings)
            record["status"] = "ok"
        except Exception as exc:
            logger.exception("cell %s failed", cell.cell_id)
            record |= {"status": "failed", "error_type": type(exc).__name__, "traceback": traceback.format_exc()}
        record["wall_time_s"] = time.perf_counter() - start
    record["peak_rss_mb"] = rss.peak_mb
    if not keep_work:
        shutil.rmtree(directory / METHOD_DIRNAME, ignore_errors=True)
    partial = record_file.with_suffix(".partial")
    partial.write_text(json.dumps(record, indent=2, default=str) + "\n")
    partial.replace(record_file)
    return record


def _worker(study_dir: Path, cell: Cell, settings: Settings, execute: Execute) -> dict[str, Any]:
    return run_cell(study_dir, cell, settings=settings, execute=execute)


def run_study(
    settings: Settings,
    *,
    size: str,
    root: Path | None = None,
    workers: int,
    limit: int | None = None,
    retry_failed: bool = False,
    execute: Execute = execute_cell,
) -> Path:
    """Run every cell without a record, then write the tables. Re-running resumes; returns the study directory.

    :param settings: what to run
    :param size: the size's name, which names the study
    :param root: where the study directory goes; the benchmarking output root by default
    :param workers: cells run at once, each on one core; 1 runs them in this process
    :param limit: run only the first ``limit`` cells, as a timing trial
    :param retry_failed: run failed cells again too
    :param execute: runs one cell
    """
    commit, dirty = git_state()
    root = root if root is not None else output_root()
    study_dir = study_dir_for(root, commit=commit, dirty=dirty, size=size)
    open_study(study_dir, settings, size=size, commit=commit, dirty=dirty)
    detail_dir(study_dir).mkdir(exist_ok=True)
    handler = _log_to(study_dir / "run.log")
    try:
        cells = benchmark_cells(settings)[:limit]
        logger.info("Study %s: %d cells", study_dir, len(cells))
        prefetch(detail_dir(study_dir), cells)  # type: ignore[arg-type]
        todo = [c for c in cells if _wants_run(read_cell(study_dir, c), retry_failed=retry_failed)]
        logger.info("%d cells already done; running %d on %d worker(s)", len(cells) - len(todo), len(todo), workers)
        _run_cells(study_dir, todo, settings=settings, workers=workers, execute=execute, n_total=len(cells))
        merge_study(study_dir)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
    return study_dir


def _wants_run(record: dict[str, Any] | None, *, retry_failed: bool) -> bool:
    return record is None or (retry_failed and record.get("status") == "failed")


def _run_cells(
    study_dir: Path, cells: list[Cell], *, settings: Settings, workers: int, execute: Execute, n_total: int
) -> None:
    done = n_total - len(cells)

    def finished(record: dict[str, Any]) -> None:
        nonlocal done
        done += 1
        reason = record["traceback"].strip().splitlines()[-1] if record["status"] == "failed" else ""
        logger.info(
            "%s %s (%d/%d) %.0f s %s", record["cell_id"], record["status"], done, n_total, record["wall_time_s"], reason
        )

    if workers <= 1:
        for cell in cells:
            finished(run_cell(study_dir, cell, settings=settings, execute=execute))
        return

    single_thread_env()
    context = multiprocessing.get_context("spawn")
    pending = list(cells)
    for attempt in range(MAX_POOL_RESTARTS + 1):
        lost: list[Cell] = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_init_worker) as pool:
            futures = {pool.submit(_worker, study_dir, cell, settings, execute): cell for cell in pending}
            for future in as_completed(futures):
                try:
                    finished(future.result())
                except BrokenProcessPool:  # noqa: PERF203 - a worker died; its cell is run again
                    lost.append(futures[future])
        if not lost:
            return
        logger.warning(
            "a worker died; %d cells unfinished (restart %d of %d)", len(lost), attempt + 1, MAX_POOL_RESTARTS
        )
        pending = sorted(lost, key=cells.index)
    logger.error("stopped after %d pool restarts; re-run to resume", MAX_POOL_RESTARTS)


def study_records(study_dir: Path) -> list[dict[str, Any]]:
    """Return the record of every finished cell of the study, in the cells' order."""
    cells = benchmark_cells(study_settings(study_dir))
    return [r for c in cells if (r := read_cell(study_dir, c)) is not None]


def merge_study(study_dir: Path) -> Path:
    """Write the study's tables from its finished cells; works on a partial study. Returns the tables' folder."""
    records = study_records(study_dir)
    n_cells = len(benchmark_cells(study_settings(study_dir)))
    logger.info(
        "%d of %d cells finished; %d failed", len(records), n_cells, sum(r["status"] == "failed" for r in records)
    )
    return write_tables(records, out_dir=study_dir / "tables")
