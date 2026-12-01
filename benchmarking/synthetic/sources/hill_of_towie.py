"""Hill of Towie open-data source adapter for the synthetic generator.

A self-contained (vendored) copy of the pieces of the
``hill-of-towie-open-source-analysis`` ``hot_open`` package needed to load
wind-up-format SCADA end to end:

- the Zenodo fetcher (``ensure_hot_data_files`` / ``download_zenodo_data``) that
  downloads and caches the Hill of Towie v2 datapack (Zenodo record ``22662930``);
- the 10-minute SCADA loader (``load_hot_10min_data``) and the wide-to-long reshape
  (``scada_wide_to_long``) that keeps source-native ``wtc_*`` tag names;
- ``load_hot_scada`` that ties them together and returns source-native long SCADA plus
  turbine metadata;
- ``long_to_wind_up_format``, the v0-only on-ramp that aliases the source columns to
  :class:`~wind_up.constants.DataColumns` names and derives ``PitchAngleMean`` /
  ``ShutdownDuration``.

Copied rather than imported so ``benchmarking`` stays hermetic and depends on
``wind_up`` only for :class:`~wind_up.constants.DataColumns` (used by the v0 on-ramp).
``requests`` and ``tqdm`` are imported lazily inside the network/IO functions so the pure
transforms import without them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from zipfile import ZipFile

import pandas as pd

from benchmarking import env
from wind_up.layout import Layout
from wind_up.schema import ColumnSchema
from wind_up_v0.constants import DataColumns

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    import requests

logger = logging.getLogger(__name__)

TIMEBASE_S = 600
HOT_V2_RECORD_ID = "22662930"
ZENODO_METADATA_FILENAME = "zenodo_dataset_metadata.json"
ZENODO_DOWNLOAD_LOCK_FILENAME = ".zenodo_download.lock"
HOT_FIRST_WTG = 1
HOT_LAST_WTG = 21
_HOT_SERIAL_OFFSET = 2304509

BYTES_IN_1MB = 1024 * 1024
CHUNK_SIZE = 10 * BYTES_IN_1MB
SMALL_FILE_THRESHOLD_BYTES = 2 * BYTES_IN_1MB

# Network resilience knobs for streamed Zenodo downloads. ``timeout`` is passed to
# ``requests.get`` as a ``(connect, read)`` tuple; with ``stream=True`` the read
# value is the budget *between* received chunks.
_CONNECT_TIMEOUT_S = 10
_READ_TIMEOUT_S = 60
_MAX_DOWNLOAD_ATTEMPTS = 10
_BACKOFF_BASE_S = 2.0
_MAX_BACKOFF_S = 30.0
_HTTP_PARTIAL_CONTENT = 206
_HTTP_TOO_MANY_REQUESTS = 429
_HTTP_SERVER_ERROR = 500


class TruncatedDownloadError(Exception):
    """A streamed download ended before the file's full byte count arrived."""


def _write_atomically(path: Path, write: Callable[[Path], object]) -> None:
    """Write ``path`` via ``write(tmp)`` on a sibling temp file, then rename it into place.

    Several pytest-xdist workers share one data directory, so a reader in one process must never
    see a file another process is half way through writing: it sees the old file or the new one.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        write(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def zenodo_record_dir(record_id: str) -> Path:
    """Return the directory one Zenodo record is downloaded into, creating it if needed.

    ``<data root>/<record id>``, the data root being :func:`benchmarking.env.data_root`. One directory
    per record, so files never collide.
    """
    path = env.data_root() / record_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_data_dir() -> Path:
    """Return the local Hill of Towie data/cache directory: its Zenodo record's directory."""
    return zenodo_record_dir(HOT_V2_RECORD_ID)


# --------------------------------------------------------------------------------------
# Zenodo fetch
# --------------------------------------------------------------------------------------
def zenodo_record_files(
    record_id: str,
    *,
    output_dir: Path,
    cache_overwrite: bool = False,
) -> list[dict]:
    """Return the file entries (``key``, ``size``, ...) of a Zenodo record, caching its metadata in ``output_dir``."""
    import requests  # noqa: PLC0415  (lazy: keep network deps out of the import path)

    metadata_fpath = output_dir / ZENODO_METADATA_FILENAME
    if not cache_overwrite and metadata_fpath.is_file():
        logger.info("Loading metadata from %s", metadata_fpath)
        with metadata_fpath.open() as f:
            return json.load(f)["files"]
    logger.info("Fetching metadata from zenodo...")
    output_dir.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        content = _fetch_record_metadata(session, record_id)
    _write_atomically(metadata_fpath, lambda tmp: tmp.write_text(json.dumps(content)))
    logger.info("Saved metadata to %s", metadata_fpath)
    return content["files"]


def _fetch_record_metadata(session: requests.Session, record_id: str) -> dict:
    """Return a Zenodo record's metadata, retrying transient failures like a file download does."""
    import requests  # noqa: PLC0415  (lazy: keep network deps out of the import path)

    url = f"https://zenodo.org/api/records/{record_id}"
    for attempt in range(1, _MAX_DOWNLOAD_ATTEMPTS + 1):
        try:
            with session.get(url, timeout=(_CONNECT_TIMEOUT_S, _READ_TIMEOUT_S)) as r:
                r.raise_for_status()
                return r.json()
        except requests.RequestException as e:  # noqa: PERF203  (a retry loop)
            if not _is_retryable(e) or attempt == _MAX_DOWNLOAD_ATTEMPTS:
                raise
            sleep_s = min(_BACKOFF_BASE_S * (2 ** (attempt - 1)), _MAX_BACKOFF_S)
            logger.warning(
                "Metadata request %d/%d for Zenodo record %s failed (%s). Sleeping %.1fs before retrying.",
                attempt,
                _MAX_DOWNLOAD_ATTEMPTS,
                record_id,
                e,
                sleep_s,
            )
            time.sleep(sleep_s)
    msg = "unreachable: retry loop should have returned or raised"
    raise RuntimeError(msg)


def download_zenodo_data(
    record_id: str,
    *,
    output_dir: Path | None = None,
    filenames: Collection[str] | None = None,
    cache_overwrite: bool = False,
) -> None:
    """Download and cache files from zenodo.org."""
    import requests  # noqa: PLC0415  (lazy: keep network deps out of the import path)

    output_dir = output_dir if output_dir is not None else get_data_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock  # noqa: PLC0415  (lazy, like requests)

    # Held for the whole download: processes sharing ``output_dir`` (pytest-xdist workers on a cold
    # cache) otherwise stream into the same file, and one's discard of an over-long file deletes
    # it under another. A process that waited here finds the files whole and skips them.
    with FileLock(output_dir / ZENODO_DOWNLOAD_LOCK_FILENAME):
        remote_files = zenodo_record_files(record_id, output_dir=output_dir, cache_overwrite=cache_overwrite)

        # One Session for the whole download so its connection pool (and every socket) is
        # closed deterministically on exit. A per-call ``requests.get`` closes its transient
        # pool before the streamed response's socket is released back to it, leaking the
        # socket until GC -- which trips ``filterwarnings = error`` via ResourceWarning.
        with requests.Session() as session:
            if filenames is None:
                files_to_download: list[dict] = list(remote_files)
            else:
                files_to_download = list(_check_name_of_files_to_download(filenames, remote_files))
            required_keys = {f["key"] for f in files_to_download}
            # Auto-include any small file in the record (READMEs, deployment reports, ...).
            for rf in remote_files:
                if rf["size"] < SMALL_FILE_THRESHOLD_BYTES and rf["key"] not in required_keys:
                    files_to_download.append(rf)

            downloaded_files = 0
            n_files_to_download = len(files_to_download)
            for i_file, file_to_download in enumerate(files_to_download, start=1):
                is_required = file_to_download["key"] in required_keys
                downloaded_files += _download_one_file(
                    session,
                    file_to_download,
                    output_dir,
                    cache_overwrite=cache_overwrite,
                    is_required=is_required,
                    progress_prefix=f"[{i_file}/{n_files_to_download}]",
                )
        logger.info("Download finished: %s new files cached at %s", downloaded_files, output_dir)


def _download_one_file(
    session: requests.Session,
    file_entry: dict,
    output_dir: Path,
    *,
    cache_overwrite: bool,
    is_required: bool,
    progress_prefix: str,
) -> int:
    """Download a single Zenodo file. Returns 1 if a new file was written, 0 otherwise.

    Uses the caller's :class:`requests.Session` so its connection pool is closed once
    by the caller, releasing every socket deterministically rather than at GC.

    Retries up to ``_MAX_DOWNLOAD_ATTEMPTS`` times on transient network errors, truncated
    streams and server-side statuses (429, 5xx), with capped exponential backoff and
    partial downloads resumed via a ``Range`` header. Required files re-raise after
    exhausting retries; optional small files warn and clean up.
    """
    import requests  # noqa: PLC0415  (lazy: keep network deps out of the import path)
    from tqdm import tqdm  # noqa: PLC0415

    _file_name = file_entry["key"]
    _file_size = file_entry["size"]
    _file_url = file_entry["links"]["self"]
    dst_fpath = output_dir / _file_name

    if cache_overwrite and dst_fpath.is_file():
        dst_fpath.unlink()

    if dst_fpath.is_file() and dst_fpath.stat().st_size == _file_size:
        logger.info("%s File %s already exists. Skipping download.", progress_prefix, dst_fpath)
        return 0

    logger.info("%s Beginning file download from Zenodo: %s...", progress_prefix, _file_name)
    for attempt in range(1, _MAX_DOWNLOAD_ATTEMPTS + 1):
        is_last_attempt = attempt == _MAX_DOWNLOAD_ATTEMPTS
        existing_size = dst_fpath.stat().st_size if dst_fpath.is_file() else 0
        if existing_size > _file_size:
            # Longer than Zenodo records it, so a resume appended bytes the file already had.
            # Discarded rather than resumed: appending again cannot shorten it, and a Range
            # request past the end is refused with a 4xx that is not worth retrying.
            logger.warning(
                "%s %s is %d bytes against the %d Zenodo records; discarding it and starting afresh.",
                progress_prefix,
                dst_fpath,
                existing_size,
                _file_size,
            )
            dst_fpath.unlink()
            existing_size = 0
        headers = {"Range": f"bytes={existing_size}-"} if existing_size > 0 else {}
        try:
            # ``with`` on the response so its socket closes on every exit path, including
            # a raise_for_status() failure, rather than lingering until GC.
            with session.get(
                _file_url,
                stream=True,
                timeout=(_CONNECT_TIMEOUT_S, _READ_TIMEOUT_S),
                headers=headers,
            ) as result:
                result.raise_for_status()
                # If we requested a Range but the server returned 200, it ignored it.
                resume = existing_size > 0 and result.status_code == _HTTP_PARTIAL_CONTENT
                if existing_size > 0 and not resume:
                    logger.info(
                        "%s Server did not honor Range request (status %s); restarting from byte 0.",
                        progress_prefix,
                        result.status_code,
                    )
                    existing_size = 0
                file_mode = "ab" if resume else "wb"
                remaining_bytes = max(0, _file_size - existing_size)
                with (
                    Path.open(dst_fpath, file_mode) as f,
                    tqdm(
                        total=remaining_bytes,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=f"Downloading {_file_name} ({_file_size / BYTES_IN_1MB:.2f} MB)",
                    ) as pbar,
                ):
                    for chunk in result.iter_content(chunk_size=CHUNK_SIZE):
                        f.write(chunk)
                        pbar.update(len(chunk))
            written = dst_fpath.stat().st_size
            if written != _file_size:
                msg = f"stream left {written} bytes on disk against the {_file_size} Zenodo records"
                raise TruncatedDownloadError(msg)  # noqa: TRY301  (routed through the retry handler below)
        except (requests.RequestException, TruncatedDownloadError) as e:
            if _is_retryable(e) and not is_last_attempt:
                partial_size = dst_fpath.stat().st_size if dst_fpath.is_file() else 0
                sleep_s = min(_BACKOFF_BASE_S * (2 ** (attempt - 1)), _MAX_BACKOFF_S)
                logger.warning(
                    "%s Download attempt %d/%d for %s failed (%s). Have %d/%d bytes. Sleeping %.1fs before retrying.",
                    progress_prefix,
                    attempt,
                    _MAX_DOWNLOAD_ATTEMPTS,
                    _file_name,
                    e,
                    partial_size,
                    _file_size,
                    sleep_s,
                )
                time.sleep(sleep_s)
                continue
            return _resolve_download_failure(
                exc=e,
                dst_fpath=dst_fpath,
                file_name=_file_name,
                is_required=is_required,
                progress_prefix=progress_prefix,
            )
        else:
            return 1

    msg = "unreachable: retry loop should have returned or raised"
    raise RuntimeError(msg)


def _is_retryable(exc: Exception) -> bool:
    """Whether a failed download attempt is worth retrying.

    Retryable: dropped or timed-out connections, truncated streams, and the server-side
    statuses Zenodo returns under load (429, 5xx). Not retryable: 4xx other than 429.
    """
    import requests  # noqa: PLC0415  (lazy: keep network deps out of the import path)

    if isinstance(exc, requests.ConnectionError | requests.Timeout | requests.exceptions.ChunkedEncodingError):
        return True
    if isinstance(exc, requests.HTTPError):
        status = exc.response.status_code if exc.response is not None else None
        return status is not None and (status >= _HTTP_SERVER_ERROR or status == _HTTP_TOO_MANY_REQUESTS)
    return isinstance(exc, TruncatedDownloadError)


def _resolve_download_failure(
    *,
    exc: Exception,
    dst_fpath: Path,
    file_name: str,
    is_required: bool,
    progress_prefix: str,
) -> int:
    """Re-raise for required files; warn-and-clean for optional ones."""
    if is_required:
        # Leave partial bytes on disk so a subsequent run can resume via Range.
        raise exc
    logger.warning(
        "%s Failed to download optional small file %s: %s. Continuing.",
        progress_prefix,
        file_name,
        exc,
    )
    if dst_fpath.is_file():
        dst_fpath.unlink()
    return 0


def _cached_file_sizes(target_dir: Path) -> dict[str, int]:
    """Return ``{filename: size}`` from the cached Zenodo metadata in ``target_dir``.

    Empty when the metadata cache is missing or unreadable; the next successful fetch
    rewrites the cache.
    """
    metadata_fpath = target_dir / ZENODO_METADATA_FILENAME
    if not metadata_fpath.is_file():
        return {}
    try:
        with metadata_fpath.open() as f:
            content = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return {rf["key"]: rf["size"] for rf in content.get("files", []) if "key" in rf and "size" in rf}


def _is_cached_complete(fpath: Path, expected_size: int | None) -> bool:
    """Whether ``fpath`` holds a whole file: present, and exactly the size Zenodo records.

    A file left short by an interrupted download is not complete, and one left long by a resume
    that re-appended bytes is corrupt; either way the caller re-downloads rather than handing a
    broken zip to the reader. Size is unknown, hence unenforced, when the metadata cache has no
    entry for the file.
    """
    if not fpath.is_file():
        return False
    return expected_size is None or fpath.stat().st_size == expected_size


def _missing_small_files_from_cached_metadata(target_dir: Path) -> list[str]:
    """Return small-file keys absent from ``target_dir`` per cached Zenodo metadata."""
    return [
        key
        for key, size in _cached_file_sizes(target_dir).items()
        if size < SMALL_FILE_THRESHOLD_BYTES and not (target_dir / key).is_file()
    ]


def ensure_hot_data_files(filenames: Collection[str], *, data_dir: Path | None = None) -> None:
    """Download missing Hill of Towie v2 data files from Zenodo.

    Idempotent: makes no network call when every requested file is present at its full
    recorded size and cached metadata shows no missing small files. A file left short by
    an interrupted download counts as missing, so the next call resumes it.
    """
    target_dir = data_dir if data_dir is not None else get_data_dir()
    requested = list(filenames)
    cached_sizes = _cached_file_sizes(target_dir)
    missing_requested = [f for f in requested if not _is_cached_complete(target_dir / f, cached_sizes.get(f))]
    missing_small = _missing_small_files_from_cached_metadata(target_dir)
    if not missing_requested and not missing_small:
        logger.info(
            "ensure_hot_data_files: all %d requested files already present at %s, skipping download",
            len(requested),
            target_dir,
        )
        return
    logger.info(
        "ensure_hot_data_files: downloading from Zenodo record %s into %s "
        "(missing requested: %s; missing small files: %s)",
        HOT_V2_RECORD_ID,
        target_dir,
        missing_requested,
        missing_small,
    )
    download_zenodo_data(record_id=HOT_V2_RECORD_ID, output_dir=target_dir, filenames=missing_requested)


def _check_name_of_files_to_download(filenames: Collection[str], remote_files: Collection[dict]) -> Collection[dict]:
    requested_filenames = set(filenames)
    remote_filenames = {i["key"] for i in remote_files}
    if not requested_filenames.issubset(remote_filenames):
        msg = (
            "Could not find all files in the Zenodo record. "
            f"Missing files: {requested_filenames.difference(remote_filenames)}"
        )
        raise ValueError(msg)
    return [i for i in remote_files if i["key"] in requested_filenames]


# --------------------------------------------------------------------------------------
# 10-minute SCADA loading + wind-up-format conversion
# --------------------------------------------------------------------------------------
class WPSBackupFileField(NamedTuple):
    """Hill of Towie field and table mapping."""

    alias: str
    field_name: str
    table_name: str


# Source-native Hill of Towie tag names referenced by ``HOT_COLUMNS`` (the source-native schema
# methods see). Defined once here and reused below in ``hill_of_towie_fields`` so each tag string
# lives in exactly one place, while ``HOT_COLUMNS`` is built directly from these tags rather than
# routed through the v0 ``DataColumns`` vocabulary (which stays confined to the on-ramp aliases).
_TAG_ACTIVE_POWER_MEAN = "wtc_ActPower_mean"
_TAG_WIND_SPEED_MEAN = "wtc_AcWindSp_mean"
_TAG_WIND_SPEED_SD = "wtc_AcWindSp_stddev"
_TAG_GEN_RPM_MEAN = "wtc_GenRpm_mean"
# Diagnostics-only tags (not estimation inputs): see ``ColumnSchema`` and the shared per-run
# diagnostics. ``wtc_NacelPos_mean`` is a wind-direction proxy for plotting only.
_TAG_PITCH_MEAN = "wtc_PitcPosA_mean"
_TAG_REACTIVE_POWER_MEAN = "wtc_ReactPwr_mean"
_TAG_NACELLE_POSITION_MEAN = "wtc_NacelPos_mean"
_TAG_AMBIENT_TEMP_MEAN = "wtc_AmbieTmp_mean"
_TAG_AVAILABILITY = "wtc_ScReToOp_timeon"
# Reference active-power companion statistics (Issue 11): within-period max/min/SD of active power.
# The SD in particular is a calibration-stable, farm-sited turbulence proxy a method may opt into
# as reference features; the mean stays the primary signal.
_TAG_ACTIVE_POWER_MAX = "wtc_ActPower_max"
_TAG_ACTIVE_POWER_MIN = "wtc_ActPower_min"
_TAG_ACTIVE_POWER_SD = "wtc_ActPower_stddev"
_TAG_POWER_SETPOINT = "wtc_PowerRef_endvalue"


hill_of_towie_fields = [
    WPSBackupFileField(
        alias=DataColumns.active_power_mean, field_name=_TAG_ACTIVE_POWER_MEAN, table_name="tblSCTurGrid"
    ),
    WPSBackupFileField(alias=DataColumns.active_power_sd, field_name=_TAG_ACTIVE_POWER_SD, table_name="tblSCTurGrid"),
    WPSBackupFileField(alias="ActivePowerMax", field_name=_TAG_ACTIVE_POWER_MAX, table_name="tblSCTurGrid"),
    WPSBackupFileField(alias="ActivePowerMin", field_name=_TAG_ACTIVE_POWER_MIN, table_name="tblSCTurGrid"),
    WPSBackupFileField(alias="ReactivePowerMean", field_name="wtc_ReactPwr_mean", table_name="tblSCTurGrid"),
    WPSBackupFileField(alias=DataColumns.wind_speed_mean, field_name=_TAG_WIND_SPEED_MEAN, table_name="tblSCTurbine"),
    WPSBackupFileField(alias=DataColumns.wind_speed_sd, field_name=_TAG_WIND_SPEED_SD, table_name="tblSCTurbine"),
    WPSBackupFileField(alias=DataColumns.yaw_angle_mean, field_name="wtc_NacelPos_mean", table_name="tblSCTurbine"),
    WPSBackupFileField(alias=DataColumns.yaw_angle_min, field_name="wtc_NacelPos_min", table_name="tblSCTurbine"),
    WPSBackupFileField(alias=DataColumns.yaw_angle_max, field_name="wtc_NacelPos_max", table_name="tblSCTurbine"),
    WPSBackupFileField(alias=DataColumns.gen_rpm_mean, field_name=_TAG_GEN_RPM_MEAN, table_name="tblSCTurbine"),
    WPSBackupFileField(alias="pitch_angle_a", field_name="wtc_PitcPosA_mean", table_name="tblSCTurbine"),
    WPSBackupFileField(alias="pitch_angle_b", field_name="wtc_PitcPosB_mean", table_name="tblSCTurbine"),
    WPSBackupFileField(alias="pitch_angle_c", field_name="wtc_PitcPosC_mean", table_name="tblSCTurbine"),
    WPSBackupFileField(alias=DataColumns.ambient_temp, field_name="wtc_AmbieTmp_mean", table_name="tblSCTurTemp"),
    WPSBackupFileField(
        alias="Time ready to operate in period", field_name="wtc_ScReToOp_timeon", table_name="tblSCTurFlag"
    ),
    WPSBackupFileField(alias="YawOperationCounts", field_name="wtc_ScYawOpe_counts", table_name="tblSCTurFlag"),
    WPSBackupFileField(alias="PowerReference", field_name="wtc_PowerRef_endvalue", table_name="tblSCTurbine"),
]

# The Hill of Towie source-native column schema the synthetic pipeline and methods see. The
# raw 10-min tag names (``wtc_*``) are kept as-is (no v0 aliasing); the long-format turbine
# identifier is ``TurbineName`` (assigned by :func:`scada_wide_to_long`). Built directly from
# the source-native tag constants above, so the schema carries no v0 vocabulary.
HOT_TURBINE_COL = "TurbineName"
HOT_COLUMNS = ColumnSchema(
    turbine=HOT_TURBINE_COL,
    active_power=_TAG_ACTIVE_POWER_MEAN,
    active_power_min=_TAG_ACTIVE_POWER_MIN,
    wind_speed=_TAG_WIND_SPEED_MEAN,
    wind_speed_sd=_TAG_WIND_SPEED_SD,
    gen_rpm=_TAG_GEN_RPM_MEAN,
    pitch=_TAG_PITCH_MEAN,
    reactive_power=_TAG_REACTIVE_POWER_MEAN,
    nacelle_position=_TAG_NACELLE_POSITION_MEAN,
    ambient_temp=_TAG_AMBIENT_TEMP_MEAN,
    availability=_TAG_AVAILABILITY,
    power_setpoint=_TAG_POWER_SETPOINT,
)

# Baseline rated power of the Hill of Towie test turbines (kW); matches the synthetic generator's
# baseline ``rated_power_kw`` default and caps the power-model counterfactual predictions.
HOT_RATED_POWER_KW = 2300.0

# The power setpoint at the end of each record (kW), which the site operating-state labels read.
HOT_POWER_SETPOINT_COL = _TAG_POWER_SETPOINT
# The record's largest active power (kW); a reduced setpoint is curtailment only when it reaches
# HOT_CURTAILMENT_REACH of that setpoint.
HOT_ACTIVE_POWER_MAX_COL = _TAG_ACTIVE_POWER_MAX
HOT_CURTAILMENT_REACH = 0.9
# The ambient temperature the icing label reads.
HOT_AMBIENT_TEMP_COL = _TAG_AMBIENT_TEMP_MEAN
# A setpoint of 0 is a stop or a curtailment to zero; 100 kW is the one-interval limit after cut-in.
HOT_STOP_SETPOINT_KW = 0.0
HOT_STARTUP_SETPOINT_KW = 100.0
# When Hill of Towie joined the Balancing Mechanism; reduced setpoints from then on are curtailment.
HOT_BM_START = pd.Timestamp("2018-11-07", tz="UTC")
# Each turbine's noise-mode setpoints (kW).
HOT_NOISE_SETPOINTS_KW: dict[str, frozenset[float]] = {
    "T16": frozenset({1993.0, 2116.0, 2130.0, 2207.0, 2208.0, 2261.0}),
    "T17": frozenset({1993.0, 2116.0, 2130.0, 2207.0, 2208.0, 2261.0}),
    "T19": frozenset({2207.0, 2208.0}),
}
# A reduced setpoint at or above this wind speed (m/s) is the turbine's own high-wind derate.
HOT_HIGH_WIND_DERATE_MS = 20.0
# Icing: at or below HOT_ICING_MAX_TEMP_C, power under HOT_ICING_POWER_FRACTION of the turbine's
# median power at that wind speed in records above HOT_ICING_REFERENCE_MIN_TEMP_C, where that
# median is at least HOT_ICING_MIN_EXPECTED_KW and comes from at least HOT_ICING_MIN_BIN_RECORDS
# records, for at least HOT_ICING_MIN_RUN_RECORDS consecutive records.
HOT_ICING_MAX_TEMP_C = 2.0
HOT_ICING_REFERENCE_MIN_TEMP_C = 3.0
HOT_ICING_POWER_FRACTION = 0.5
HOT_ICING_MIN_EXPECTED_KW = 300.0
HOT_ICING_MIN_BIN_RECORDS = 36
HOT_ICING_MIN_RUN_RECORDS = 3

# Hub height of the Hill of Towie turbines (m); feeds the ERA5 hub-height wind-speed derivation.
HOT_HUB_HEIGHT_M = 59.0

# Rotor diameter of the Hill of Towie turbines (m), all Siemens SWT-2.3-82.
HOT_ROTOR_DIAMETER_M = 82.0

# Each Hill of Towie turbine's (latitude, longitude), from the published open-data metadata
# (``Hill_of_Towie_turbine_metadata.csv``), held here so a campaign can be declared without the download.
HOT_COORDINATES: dict[str, tuple[float, float]] = {
    "T01": (57.49921441, -3.086742896),
    "T02": (57.49626574, -3.082817716),
    "T03": (57.50206973, -3.088980479),
    "T04": (57.50196736, -3.082085466),
    "T05": (57.49891107, -3.07812382),
    "T06": (57.50024464, -3.071321578),
    "T07": (57.50513302, -3.085850762),
    "T08": (57.50465629, -3.077542275),
    "T09": (57.50827835, -3.08257274),
    "T10": (57.50542459, -3.070655631),
    "T11": (57.51184311, -3.080658605),
    "T12": (57.51081569, -3.073684523),
    "T13": (57.51666161, -3.078146735),
    "T14": (57.51376046, -3.074939555),
    "T15": (57.49941809, -3.062837374),
    "T16": (57.50513916, -3.053340822),
    "T17": (57.50662266, -3.047792556),
    "T18": (57.50429684, -3.041183981),
    "T19": (57.50859585, -3.041656952),
    "T20": (57.51202849, -3.040436127),
    "T21": (57.50978499, -3.034697307),
}

# Approximate Hill of Towie site coordinates (deg, east-positive longitude); used as the default
# site for the wake-steering solar/diurnal model.
HOT_LAT = 57.50
HOT_LON = -3.25

# The reference active-power companion statistics (max/min/SD) a method may opt into as features.
HOT_ACTIVE_POWER_STAT_COLS: tuple[str, ...] = (
    _TAG_ACTIVE_POWER_MAX,
    _TAG_ACTIVE_POWER_MIN,
    _TAG_ACTIVE_POWER_SD,
)


def _unpack_hot_10min_year(
    *,
    data_dir: Path,
    year: int,
    serial_numbers: Sequence[int],
    fields_to_load: Sequence[WPSBackupFileField],
) -> pd.DataFrame:
    """Unpack one full year zip into a wide, serial-keyed 10-min dataframe (the slow step).

    This is the expensive part of :func:`load_hot_10min_data` (reading and pivoting every monthly
    CSV in the year zip); it is cached per (year, turbine) by :func:`_load_unpacked_hot_10min`.
    The result covers the whole year (no window clipping), is keyed on serial numbers (not turbine
    names), and only includes the requested ``serial_numbers``. Columns keep their source-native
    tag names (the ``wtc_*`` field names); any v0 aliasing is the v0 baseline's concern.
    """
    from tqdm import tqdm  # noqa: PLC0415  (lazy: keep network deps out of the import path)

    tables_to_load = {x.table_name for x in fields_to_load}
    zip_path = data_dir / f"{year}.zip"
    logger.info("Beginning 10min data unpacking: %s", zip_path)
    with ZipFile(zip_path) as zip_file:
        year_dfs = []
        for _table in tqdm(tables_to_load, desc=f"unpacking {zip_path.stem}"):
            table_dfs = []
            for _month in range(1, 13):
                if (fname := f"{_table}_{year}_{_month:02d}.csv") not in zip_file.namelist():
                    continue
                _df = pd.read_csv(zip_file.open(fname), index_col=0, parse_dates=True)[
                    ["StationId", *[x.field_name for x in fields_to_load if x.table_name == _table]]
                ]
                if _df.index.name != "TimeStamp":
                    msg = f"unexpected index name, {_df.index.name =}"
                    raise ValueError(msg)
                if not isinstance(_df.index, pd.DatetimeIndex):
                    _df.index = pd.to_datetime(_df.index, format="ISO8601")
                    if not isinstance(_df.index, pd.DatetimeIndex):
                        msg = f"unexpected index type, {_df.index.name =} {type(_df.index)=}"
                        raise TypeError(msg)
                # convert to Start Format UTC
                _df.index = _df.index.tz_localize("UTC")  # type:ignore[attr-defined]
                _df.index = _df.index - pd.Timedelta(minutes=10)
                _df.index.name = "TimeStamp_StartFormat"
                # drop any timestamps not in this month; files overlap by 10 minutes
                _df = _df[(_df.index.year == year) & (_df.index.month == _month)]  # type:ignore[attr-defined,assignment]
                _df = _df[_df["StationId"].isin(serial_numbers)]
                pivoted_df = _df.pivot_table(
                    index=_df.index.name,
                    columns="StationId",
                    values=[x for x in _df.columns if x != "StationId"],
                ).swaplevel(axis=1)
                table_dfs.append(pivoted_df)
            table_df = pd.concat(table_dfs, verify_integrity=True, sort=True)
            year_dfs.append(table_df)
        return pd.concat(year_dfs, axis=1)


def _year_turbine_cache_path(
    *,
    year: int,
    serial_number: int,
    fields_to_load: Sequence[WPSBackupFileField],
    cache_dir: Path,
) -> Path:
    """Build the deterministic parquet path for one (year, turbine).

    The Zenodo record is a fixed one-zip-per-year layout, so a turbine-year is the stable unit of
    work: the path depends only on the year, the turbine, and the field set (folded into a short
    hash so a custom field selection gets its own files). It deliberately does **not** depend on
    the requested window or the rest of the turbine subset, so any study reuses these files.
    """
    fields_blob = json.dumps(
        {"fields": sorted(f"{x.table_name}.{x.field_name}->{x.alias}" for x in fields_to_load)},
        sort_keys=True,
    )
    fields_hash = hashlib.sha256(fields_blob.encode("utf-8")).hexdigest()[:16]
    wtg_number = serial_number - _HOT_SERIAL_OFFSET
    return cache_dir / f"hot10min_{year}_T{wtg_number:02d}_{fields_hash}.parquet"


def _load_unpacked_hot_10min(
    *,
    data_dir: Path,
    years_to_load: Sequence[int],
    serial_numbers: Sequence[int],
    fields_to_load: Sequence[WPSBackupFileField],
    cache_dir: Path,
) -> pd.DataFrame:
    """Return the full-year, serial-keyed 10-min df for the requested years and turbines.

    Caches one parquet per (year, turbine): a turbine-year is unpacked from its zip at most once
    and then reused for any window or turbine subset. When some requested turbines are not yet
    cached for a year, that year's zip is unpacked once for just those turbines and one parquet is
    written per turbine. Delete a file to force a re-unpack of that turbine-year.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    year_frames = []
    for year in years_to_load:
        paths = {
            serial: _year_turbine_cache_path(
                year=year,
                serial_number=serial,
                fields_to_load=fields_to_load,
                cache_dir=cache_dir,
            )
            for serial in serial_numbers
        }
        missing = [serial for serial in serial_numbers if not paths[serial].exists()]
        if missing:
            logger.info("HoT %d cache miss for turbines %s; unpacking", year, missing)
            unpacked = _unpack_hot_10min_year(
                data_dir=data_dir,
                year=year,
                serial_numbers=missing,
                fields_to_load=fields_to_load,
            )
            for serial in missing:
                serial_df = unpacked.loc[:, unpacked.columns.get_level_values(0) == serial]
                logger.info("Writing HoT cache: %s", paths[serial])
                _write_atomically(paths[serial], serial_df.to_parquet)
        per_turbine = [pd.read_parquet(paths[serial]) for serial in serial_numbers]
        year_frames.append(pd.concat(per_turbine, axis=1, sort=True))
    return pd.concat(year_frames, verify_integrity=True, sort=True)


def load_hot_10min_data(
    *,
    data_dir: Path,
    wtg_numbers: Sequence[int],
    start_dt: pd.Timestamp,
    end_dt_excl: pd.Timestamp,
    use_turbine_names: bool = True,
    custom_fields: Sequence[WPSBackupFileField] | None = None,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Return a wide 10-min SCADA dataframe for Hill of Towie (downloading year zips).

    Columns keep their source-native ``wtc_*`` tag names; the level-0 turbine key is the serial
    number, or the ``T01``-style turbine name when ``use_turbine_names``.

    The slow zip-unpacking step is cached as parquet under ``cache_dir`` (defaults to
    ``data_dir / "unpacked_cache"``), one file per (year, turbine). Because the Zenodo record is a
    fixed one-zip-per-year layout, a turbine-year is unpacked at most once and then reused for any
    window or turbine subset, so repeated studies over the same data skip re-reading every monthly
    CSV.
    """
    if str(start_dt.tz) != "UTC" or str(end_dt_excl.tz) != "UTC":
        msg = "start_dt and end_dt_excl must be in UTC"
        raise ValueError(msg)
    if end_dt_excl <= start_dt:
        msg = "end_dt_excl must be after start_dt"
        raise ValueError(msg)

    serial_numbers = [x + _HOT_SERIAL_OFFSET for x in wtg_numbers]
    first_year_to_load = start_dt.year
    last_year_to_load = (end_dt_excl - pd.Timedelta(seconds=TIMEBASE_S)).year
    years_to_load = list(range(first_year_to_load, last_year_to_load + 1))
    ensure_hot_data_files([f"{y}.zip" for y in years_to_load], data_dir=data_dir)
    fields_to_load = hill_of_towie_fields if custom_fields is None else custom_fields
    combined_df = _load_unpacked_hot_10min(
        data_dir=data_dir,
        years_to_load=years_to_load,
        serial_numbers=serial_numbers,
        fields_to_load=fields_to_load,
        cache_dir=cache_dir if cache_dir is not None else data_dir / "unpacked_cache",
    )
    if use_turbine_names:
        cols = combined_df.columns
        serial_to_name = {x: f"T{x - _HOT_SERIAL_OFFSET:02d}" for x in cols.get_level_values(0).unique()}
        combined_df.columns = cols.set_levels(  # type:ignore[attr-defined]
            [serial_to_name[x] for x in cols.levels[0]],  # type:ignore[attr-defined]
            level=0,
        )
    return (
        combined_df[(combined_df.index >= start_dt) & (combined_df.index < end_dt_excl)]
        .resample(pd.Timedelta(seconds=TIMEBASE_S))
        .first()
    )


def calc_shutdown_duration(wind_up_df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``ShutdownDuration`` column and return the wind-up dataframe.

    Downtime is the time *not* ready to operate in the period; additionally, stuck data —
    a turbine whose signals are unchanged from its own previous record (implausible, and a
    sign of frozen/wrong telemetry) — above a low-wind threshold is treated as a full
    period of downtime.
    """
    wind_up_df = wind_up_df.copy()
    wind_up_df[DataColumns.shutdown_duration] = TIMEBASE_S - wind_up_df["Time ready to operate in period"].fillna(
        TIMEBASE_S
    )
    signal_cols = [
        DataColumns.active_power_mean,
        DataColumns.active_power_sd,
        DataColumns.wind_speed_mean,
        DataColumns.wind_speed_sd,
        DataColumns.gen_rpm_mean,
        DataColumns.pitch_angle_mean,
        DataColumns.yaw_angle_mean,
    ]
    # Stuck (frozen) telemetry: every signal unchanged from the turbine's OWN previous
    # record. The frame holds one row per (timestamp, turbine) interleaved by timestamp,
    # so both the forward-fill and the diff must be grouped by turbine — an ungrouped diff
    # would compare adjacent rows belonging to different turbines, not a turbine over time.
    diffdf = (
        wind_up_df.groupby("TurbineName", observed=False)[signal_cols]
        .ffill()
        .fillna(0.0)
        .groupby(wind_up_df["TurbineName"], observed=False)
        .diff()
    )
    stuck_data = (diffdf == 0).all(axis=1)
    very_low_wind_threshold = 1.5
    very_low_wind = wind_up_df[DataColumns.wind_speed_mean] < very_low_wind_threshold
    stuck_filter = stuck_data & (~very_low_wind)
    wind_up_df.loc[stuck_filter, DataColumns.shutdown_duration] = TIMEBASE_S
    return wind_up_df


def scada_wide_to_long(scada_df: pd.DataFrame, *, columns: ColumnSchema = HOT_COLUMNS) -> pd.DataFrame:
    """Convert wide two-level ``scada_df`` to a narrow, source-native long frame.

    ``scada_df`` has two column levels (turbine, field); the result has one column level plus a
    ``columns.turbine`` identifier column, and keeps the source-native ``wtc_*`` field names. This
    is the method-facing layout: v0-specific aliasing and the derived ``PitchAngleMean`` /
    ``ShutdownDuration`` columns are added later by :func:`long_to_wind_up_format`, which only the
    v0 baseline needs.
    """
    # future_stack=True only exists in pandas >= 2.1; without it >= 2.1 emits a
    # FutureWarning (an error under the test config). Fall back for pandas 2.0.x.
    try:
        stacked = scada_df.stack(level=0, future_stack=True)  # noqa: PD013
    except TypeError:
        stacked = scada_df.stack(level=0, dropna=False)  # noqa: PD013
    return stacked.reset_index(level=1).rename(columns={"StationId": columns.turbine})


def long_to_wind_up_format(long_df: pd.DataFrame) -> pd.DataFrame:
    """Convert a source-native long frame (see :func:`scada_wide_to_long`) to wind-up format.

    Renames the Hill of Towie ``wtc_*`` tag names to their v0 :class:`DataColumns` aliases, derives
    ``PitchAngleMean`` from the three per-blade pitch columns when absent, and computes
    ``ShutdownDuration``. This is the v0 baseline's on-ramp; the rest of the pipeline never needs it.
    """
    alias_by_field = {f.field_name: f.alias for f in hill_of_towie_fields}
    wind_up_df = long_df.rename(columns=alias_by_field)
    if DataColumns.pitch_angle_mean not in wind_up_df.columns:
        wind_up_df[DataColumns.pitch_angle_mean] = wind_up_df[["pitch_angle_a", "pitch_angle_b", "pitch_angle_c"]].mean(
            axis=1
        )
    return calc_shutdown_duration(wind_up_df)


# --------------------------------------------------------------------------------------
# Turbine metadata + top-level loader
# --------------------------------------------------------------------------------------
def load_hot_metadata(*, data_dir: Path | None = None, wtg_names: Sequence[str] | None = None) -> pd.DataFrame:
    """Load Hill of Towie turbine metadata (Name, Latitude, Longitude) in wind-up format."""
    data_dir = data_dir if data_dir is not None else get_data_dir()
    ensure_hot_data_files(["Hill_of_Towie_turbine_metadata.csv"], data_dir=data_dir)
    metadata_path = data_dir / "Hill_of_Towie_turbine_metadata.csv"
    logger.info("Reading: %s", metadata_path)
    return_df = (
        pd.read_csv(metadata_path)
        .loc[:, ["Turbine Name", "Latitude", "Longitude"]]
        .rename(columns={"Turbine Name": "Name"})
        .assign(TimeZone="UTC", TimeSpanMinutes=10, TimeFormat="Start")
    )
    if wtg_names is not None:
        # only return return_df rows where the turbine name is in wtg_names
        return_df = return_df[return_df["Name"].isin(wtg_names)]
    return return_df


def hot_coords(turbines: Sequence[str]) -> dict[str, tuple[float, float]]:
    """Return the published ``(latitude, longitude)`` of each Hill of Towie turbine in ``turbines``."""
    unknown = sorted(set(turbines) - set(HOT_COORDINATES))
    if unknown:
        msg = f"{unknown} are not Hill of Towie turbines; have {sorted(HOT_COORDINATES)}"
        raise ValueError(msg)
    return {name: HOT_COORDINATES[name] for name in turbines}


def hot_turbines(turbines: Sequence[str], *, rotor_diameters: bool = True) -> pd.DataFrame:
    """Return the turbine table of ``turbines`` as :class:`~wind_up.facts.WindFarmFacts` takes it.

    :param rotor_diameters: include each rotor's diameter, :data:`HOT_ROTOR_DIAMETER_M`
    """
    coords = hot_coords(turbines)
    table = pd.DataFrame(
        {
            "name": list(coords),
            "latitude": [lat for lat, _ in coords.values()],
            "longitude": [lon for _, lon in coords.values()],
            "rated_power_kw": HOT_RATED_POWER_KW,
        }
    )
    return table.assign(rotor_diameter_m=HOT_ROTOR_DIAMETER_M) if rotor_diameters else table


def hot_layout(metadata_df: pd.DataFrame) -> Layout:
    """Return the farm :class:`~wind_up.layout.Layout` of ``metadata_df`` (as :func:`load_hot_metadata` gives).

    Every Hill of Towie turbine is a Siemens SWT-2.3-82, so each takes :data:`HOT_ROTOR_DIAMETER_M`.
    """
    return Layout.from_frame(
        pd.DataFrame(
            {
                "name": metadata_df["Name"].astype(str).to_list(),
                "latitude": metadata_df["Latitude"].astype(float).to_list(),
                "longitude": metadata_df["Longitude"].astype(float).to_list(),
                "rotor_diameter_m": HOT_ROTOR_DIAMETER_M,
            }
        )
    )


def load_hot_scada(
    *,
    start_dt: pd.Timestamp,
    end_dt_excl: pd.Timestamp,
    wtg_numbers: Sequence[int] | None = None,
    wtg_names: Sequence[str] | None = None,
    data_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download (if needed) and load source-native long Hill of Towie SCADA plus metadata.

    Downloads and caches the v2 datapack year zips from Zenodo, unpacks the requested window, and
    reshapes to a long frame with source-native ``wtc_*`` tag names (see :data:`HOT_COLUMNS`).
    Returns ``(scada_df, metadata_df)`` ready for the synthetic generator. v0-specific aliasing is
    applied later, only by the v0 baseline (see :func:`long_to_wind_up_format`).

    :param start_dt: inclusive UTC window start
    :param end_dt_excl: exclusive UTC window end
    :param wtg_numbers: turbine numbers to load; defaults to all (1..21)
    :param data_dir: data/cache directory; defaults to :func:`get_data_dir`
    """
    data_dir = data_dir if data_dir is not None else get_data_dir()
    metadata_df = load_hot_metadata(data_dir=data_dir, wtg_names=wtg_names)
    wtg_numbers = list(range(HOT_FIRST_WTG, HOT_LAST_WTG + 1)) if wtg_numbers is None else list(wtg_numbers)
    wide_scada_df = load_hot_10min_data(
        data_dir=data_dir,
        wtg_numbers=wtg_numbers,
        start_dt=start_dt,
        end_dt_excl=end_dt_excl,
    )
    scada_df = scada_wide_to_long(wide_scada_df)
    return scada_df, metadata_df
