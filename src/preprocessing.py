"""Turn the raw recordings into one table per task.

Raw inputs per session:
- a scenario log with one "Starting scenario ..." and one "Finishing scenario" line per trial,
- ``CustomHMDData_*.csv`` files (head pose, written by the HMD data handler),
- ``sensordata_*.csv`` files (eye tracking and driving inputs, written by DReyeVR).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import CONDITION_CODES, SENSOR_BOOL_COLUMNS, SEVERITY_LEVELS, TRIAL_COLUMNS

_START_RE = re.compile(
    r"^(?P<epoch>\d+)\b.*?Starting scenario with (?P<pid>\S+) severity (?P<severity>\S+)(?:\s+(?P<condition>\S+))?"
)
_FINISH_RE = re.compile(r"^(?P<epoch>\d+)\b.*?Finishing scenario")
_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


# ---------------------------------------------------------------------------
# Session log
# ---------------------------------------------------------------------------

def parse_session_log(lines: list[str] | str | Path) -> pd.DataFrame:
    """Parse the scenario log into one row per trial.

    Expected lines (epoch seconds first)::

        1733140861 INFO root: Starting scenario with 7 severity 26,6% daylight
        1733140941 INFO root: Finishing scenario

    Returns columns Start_Timestamp and End_Timestamp (milliseconds), PID, Severity (raw text)
    and Condition. A trial without a "Finishing" line gets End_Timestamp = NaN.
    """
    if isinstance(lines, (str, Path)) and Path(lines).exists():
        lines = Path(lines).read_text(encoding="utf-8").splitlines()
    rows: list[dict] = []
    for line in lines:
        line = line.strip()
        if match := _START_RE.match(line):
            rows.append({
                "Start_Timestamp": int(match["epoch"]) * 1000,
                "End_Timestamp": np.nan,
                "PID": match["pid"],
                "Severity": match["severity"],
                "Condition": match["condition"],
            })
        elif (match := _FINISH_RE.match(line)) and rows and np.isnan(rows[-1]["End_Timestamp"]):
            rows[-1]["End_Timestamp"] = int(match["epoch"]) * 1000
    trials = pd.DataFrame(rows, columns=["Start_Timestamp", "End_Timestamp", "PID", "Severity", "Condition"])
    return trials.drop_duplicates().sort_values("Start_Timestamp").reset_index(drop=True)


def clean_severity(values: pd.Series, levels: tuple[float, ...] = SEVERITY_LEVELS) -> pd.Series:
    """Convert severity text such as ``"26,6%"`` or ``"0.53"`` to the closest study level in percent.

    Values given as fractions (all values <= 1) are scaled to percent first.
    Text that is not a number becomes NaN.
    """
    text = values.astype("string").str.replace("%", "", regex=False).str.replace(",", ".", regex=False)
    numbers = pd.to_numeric(text.str.strip(), errors="coerce").astype(float)
    if numbers.notna().any() and numbers.max() <= 1.0:
        numbers = numbers * 100.0
    return snap_to_levels(numbers, levels)


def snap_to_levels(values: pd.Series, levels: tuple[float, ...] = SEVERITY_LEVELS) -> pd.Series:
    """Replace each value by the nearest level; NaN stays NaN."""
    arr = np.asarray(levels, dtype=float)
    numbers = values.to_numpy(dtype=float)
    snapped = arr[np.abs(numbers[:, None] - arr[None, :]).argmin(axis=1)]
    snapped[np.isnan(numbers)] = np.nan
    return pd.Series(snapped, index=values.index, name=values.name)


def encode_condition(values: pd.Series) -> pd.Series:
    """Map "daylight"/"nightlight" to 1/0. Unknown labels become NaN."""
    return values.astype("string").str.strip().str.lower().map(CONDITION_CODES).astype(float)


# ---------------------------------------------------------------------------
# Raw recordings
# ---------------------------------------------------------------------------

def unique_timestamps(timestamps: pd.Series, fps: float = 30.0) -> pd.Series:
    """Separate repeated timestamps by 1000/fps ms; unique timestamps are left unchanged.

    """
    ts = timestamps.astype(float)
    repeat = ts.groupby(ts).cumcount()
    return ts + repeat * (1000.0 / fps)


def load_recordings(paths: list[str | Path], fps: float = 30.0) -> pd.DataFrame:
    """Read and concatenate CSV recordings, adding ``timestamp_ms`` and the source file name."""
    frames = []
    for path in sorted(map(Path, paths)):
        frame = pd.read_csv(path, low_memory=False)
        frame["timestamp_ms"] = unique_timestamps(frame["Timestamp"], fps=fps)
        frame["source_file"] = path.name
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("no recording files given")
    return pd.concat(frames, ignore_index=True)


def assign_trials(
    samples: pd.DataFrame,
    trials: pd.DataFrame,
    time_col: str = "timestamp_ms",
    fallback_duration_ms: float = 100_000,
) -> pd.DataFrame:
    """Label every sample with PID, Severity and Condition of the trial it falls into.

    A trial runs from Start_Timestamp to End_Timestamp. If End_Timestamp is missing, it runs to the
    next start (or for ``fallback_duration_ms`` for the last trial). Samples outside every trial,
    for example during the questionnaires between drives, get NaN.
    """
    trials = trials.sort_values("Start_Timestamp").reset_index(drop=True)
    starts = trials["Start_Timestamp"].to_numpy(dtype=float)
    next_starts = np.append(starts[1:], starts[-1] + fallback_duration_ms)
    ends = trials["End_Timestamp"].to_numpy(dtype=float)
    ends = np.where(np.isnan(ends), next_starts, np.minimum(ends, next_starts))

    t = samples[time_col].to_numpy(dtype=float)
    idx = np.searchsorted(starts, t, side="right") - 1
    inside = (idx >= 0) & (t < ends[np.clip(idx, 0, None)])

    labelled = samples.copy()
    for col in TRIAL_COLUMNS:
        values = trials[col].to_numpy(dtype=object)[np.clip(idx, 0, None)]
        labelled[col] = pd.Series(np.where(inside, values, None), index=samples.index, dtype=object)
    labelled["Severity"] = pd.to_numeric(labelled["Severity"], errors="coerce")
    return labelled


def trial_key(frame: pd.DataFrame) -> pd.Series:
    """One string per trial, e.g. ``"7_26.6_daylight"``."""
    return (
        frame["PID"].astype(str) + "_" + frame["Severity"].map("{:.1f}".format) + "_" + frame["Condition"].astype(str)
    )


def merge_hmd_and_sensor(
    hmd: pd.DataFrame, sensor: pd.DataFrame, tolerance_ms: float = 20.0
) -> pd.DataFrame:
    """Attach to every HMD sample the nearest sensor sample of the same trial.

    Both tables must already carry the trial columns. Samples outside a trial are dropped.
    Sensor columns stay NaN when no sensor sample lies within ``tolerance_ms``.
    Adds ``sensor_matched`` (a sensor sample was found) and ``in_sensor_span`` (the HMD sample lies
    between the first and the last sensor sample of its trial, i.e. the sensor was recording).
    """
    hmd = hmd.dropna(subset=["PID", "Severity", "Condition"]).copy()
    sensor = sensor.dropna(subset=["PID", "Severity", "Condition"]).copy()
    hmd["key"] = trial_key(hmd)
    sensor["key"] = trial_key(sensor)

    sensor = sensor.drop(columns=TRIAL_COLUMNS).rename(
        columns={"Timestamp": "sensor_Timestamp", "source_file": "sensor_source_file"}
    )
    sensor["sensor_timestamp_ms"] = sensor["timestamp_ms"]
    merged = pd.merge_asof(
        hmd.sort_values("timestamp_ms"),
        sensor.sort_values("timestamp_ms"),
        on="timestamp_ms",
        by="key",
        direction="nearest",
        tolerance=tolerance_ms,
    )
    merged["sensor_matched"] = merged["sensor_timestamp_ms"].notna()
    span = sensor.groupby("key")["timestamp_ms"].agg(["min", "max"])
    first = merged["key"].map(span["min"])
    last = merged["key"].map(span["max"])
    merged["in_sensor_span"] = (merged["timestamp_ms"] >= first - tolerance_ms) & (merged["timestamp_ms"] <= last + tolerance_ms)
    return merged.sort_values(["PID", "Severity", "Condition", "timestamp_ms"]).reset_index(drop=True)


def split_by_task(merged: pd.DataFrame, marker_col: str = "in_sensor_span") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split merged samples into the following task (sensor recording active) and the parking task
    (HMD only).

    The time span of the sensor recording decides, so a single missing field does not move a sample
    to the other task. Check this rule against the study protocol.
    """
    has_sensor = merged[marker_col].fillna(False).astype(bool)
    following = merged[has_sensor].copy()
    parking = merged[~has_sensor].dropna(axis=1, how="all").copy()
    return following, parking


# ---------------------------------------------------------------------------
# Text columns written by Python / Unreal
# ---------------------------------------------------------------------------

def parse_numbers(value: object, expected: int) -> list[float]:
    """Extract exactly ``expected`` numbers from text such as ``"[1.2  -3.4 5e-2]"``,
    ``"X=1 Y=2 Z=3"`` or ``"[array([1., 2., 3.]), array([0., 180., 0.])]"``. Otherwise NaNs.
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        numbers = list(np.asarray(value, dtype=float).ravel())
    elif isinstance(value, str):
        numbers = [float(x) for x in _NUMBER_RE.findall(value)]
    else:
        numbers = []
    return numbers if len(numbers) == expected else [np.nan] * expected


def expand_vector_column(
    frame: pd.DataFrame, column: str, new_columns: list[str], drop: bool = True
) -> pd.DataFrame:
    """Split a text column holding a vector into numeric columns (no ``eval``)."""
    values = frame[column].map(lambda v: parse_numbers(v, len(new_columns)))
    expanded = pd.DataFrame(values.tolist(), index=frame.index, columns=new_columns)
    out = pd.concat([frame, expanded], axis=1)
    return out.drop(columns=[column]) if drop else out


def clean_sensor_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Parse the vector text columns and make the validity flags proper booleans."""
    out = frame.copy()
    vector_columns = {
        "camera_rotation": ["camerarotation_x", "camerarotation_y", "camerarotation_z"],
        "camera_location": ["cameralocation_x", "cameralocation_y", "cameralocation_z"],
        "focus_actor_pt": ["focusactorpt_x", "focusactorpt_y", "focusactorpt_z"],
        "transform": [
            "gaze_position_x", "gaze_position_y", "gaze_position_z",
            "gaze_rotation_pitch", "gaze_rotation_yaw", "gaze_rotation_roll",
        ],
    }
    for column, names in vector_columns.items():
        if column in out:
            out = expand_vector_column(out, column, names)
    for column in SENSOR_BOOL_COLUMNS:
        if column in out:
            out[column] = out[column].map(_to_bool).astype(bool)
    return out


def _to_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "1.0"}
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return bool(value)
