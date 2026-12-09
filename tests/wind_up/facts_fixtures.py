"""A small wind farm's facts for the facts, analysis and method tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wind_up.change import Change
from wind_up.facts import WindFarmFacts
from wind_up.schema import ColumnSchema

COLS = ColumnSchema(
    turbine="turbine",
    active_power="power",
    wind_speed="wind_speed",
    availability="available_s",
    pitch="pitch",
)
TIMEBASE = pd.Timedelta(minutes=10)
FULL = TIMEBASE.total_seconds()
RATED = 2000.0
START = pd.Timestamp("2020-01-01", tz="UTC")
NAMES = ("T1", "T2", "T3", "T4")


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def at(hours: float) -> pd.Timestamp:
    """The timestamp ``hours`` after the records start."""
    return START + pd.Timedelta(hours=hours)


def records(n: int = 36, *, turbines: tuple[str, ...] = NAMES) -> pd.DataFrame:
    """``n`` normally operating ten-minute records of each turbine, every signal varying."""
    index = pd.date_range(START, periods=n, freq=TIMEBASE, tz="UTC")
    values = np.arange(n, dtype=float)
    frames = [
        pd.DataFrame(
            {
                COLS.turbine: name,
                COLS.active_power: 1000.0 + 10.0 * i + values,
                COLS.wind_speed: 8.0 + values / 10,
                COLS.availability: FULL,
                COLS.pitch: 1.0 + values / 10,
            },
            index=index,
        )
        for i, name in enumerate(turbines)
    ]
    return pd.concat(frames).sort_index(kind="stable")


def turbine_table(turbines: tuple[str, ...] = NAMES, **columns: object) -> pd.DataFrame:
    """A turbine table on a north-south line, 500 m apart."""
    table = pd.DataFrame(
        {
            "name": list(turbines),
            "latitude": [57.5 + 0.0045 * i for i in range(len(turbines))],
            "longitude": -3.0,
            "rated_power_kw": RATED,
            "rotor_diameter_m": 100.0,
        }
    )
    return table.assign(**columns)


def permanent(
    name: str = "blades", *, turbines: tuple[str, ...] = ("T1",), hours: float = 3.0, **fields: object
) -> Change:
    """A modification on from ``hours`` after the records start."""
    return Change(name=name, kind="modification", turbines=turbines, timing=at(hours), **fields)  # type: ignore[arg-type]


def modification(
    name: str = "blades", *, turbines: tuple[str, ...] | list[str] = ("T1",), timing: object = None, **fields: object
) -> Change:
    """A modification of ``turbines`` with ``timing``."""
    return Change(name=name, kind="modification", turbines=turbines, timing=timing, **fields)  # type: ignore[arg-type]


def data_issue(
    name: str = "bad data", *, turbines: list[str] | None = None, timing: object = None, withholds: object = "all"
) -> Change:
    """A data issue of ``turbines``, every turbine when None, over ``timing``."""
    return Change(name=name, kind="data_issue", turbines=turbines, timing=timing, withholds=withholds)  # type: ignore[arg-type]


def condition(
    name: str = "curtailed", *, turbines: list[str] | None = None, timing: object = None, state: str
) -> Change:
    """An operating condition of ``turbines``, every turbine when None, over ``timing``."""
    return Change(name=name, kind="operating_condition", turbines=turbines, timing=timing, operating_state=state)


def toggle_frame(n: int = 36, *, block: int = 3, first: int = 6) -> pd.DataFrame:
    """A toggle signal over ``n`` records: neither state for ``first`` records, then off and on in turn."""
    index = pd.date_range(START, periods=n, freq=TIMEBASE, tz="UTC")
    position = np.arange(n) - first
    started = position >= 0
    on = started & ((position // block) % 2 == 1)
    return pd.DataFrame({"toggle_on": on, "toggle_off": started & ~on}, index=index)


def facts(frame: pd.DataFrame | None = None, **fields: object) -> WindFarmFacts:
    """The fixture farm's facts, with ``fields`` replacing the defaults."""
    given: dict[str, object] = {
        "records": records() if frame is None else frame,
        "columns": COLS,
        "timebase": TIMEBASE,
        "turbines": turbine_table(),
        "changes": [permanent()],
    }
    given.update(fields)
    return WindFarmFacts(**given)  # type: ignore[arg-type]
