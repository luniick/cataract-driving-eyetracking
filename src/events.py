"""Fixation and saccade detection for gaze recorded at an irregular rate (about 25-30 Hz).

Common detectors (for example in pymovements) expect a constant sampling interval. The HMD eye
tracker delivers samples at an irregular rate, so this module implements the two classic algorithms
directly, on gaze angles in degrees and on the real timestamps:
- fixations: dispersion threshold (I-DT, Salvucci & Goldberg 2000)
- saccades: velocity threshold (I-VT)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import TRIAL_COLUMNS
from .geometry import angle_between, fick_to_vector, wrap_degrees

FIXATION_COLUMNS = ["onset_ms", "offset_ms", "duration_ms", "az", "el", "n_samples"]
SACCADE_COLUMNS = ["onset_ms", "offset_ms", "duration_ms", "amplitude_deg", "peak_velocity_deg_s"]


def _valid_segments(az: np.ndarray, el: np.ndarray, t: np.ndarray, max_gap_ms: float) -> list[tuple[int, int]]:
    """Index ranges [start, stop) without NaNs and without time gaps above ``max_gap_ms``."""
    ok = np.isfinite(az) & np.isfinite(el) & np.isfinite(t)
    segments, start = [], None
    for i in range(len(t)):
        breaks = not ok[i] or (start is not None and t[i] - t[i - 1] > max_gap_ms)
        if breaks and start is not None:
            segments.append((start, i))
            start = None
        if ok[i] and start is None:
            start = i
    if start is not None:
        segments.append((start, len(t)))
    return segments


def angular_velocity(az, el, t_ms, max_gap_ms: float = 100.0) -> np.ndarray:
    """Angular speed in degrees/second between each sample and the previous one (first = NaN)."""
    az, el, t = (np.asarray(v, dtype=float) for v in (az, el, t_ms))
    vectors = fick_to_vector(az, el)
    step = angle_between(vectors[1:], vectors[:-1])
    dt = np.diff(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        velocity = step / (dt / 1000.0)
    velocity[(dt <= 0) | (dt > max_gap_ms)] = np.nan
    return np.concatenate([[np.nan], velocity])


def detect_saccades(
    az, el, t_ms, velocity_threshold: float = 30.0, max_gap_ms: float = 100.0
) -> pd.DataFrame:
    """Saccades = runs of samples faster than ``velocity_threshold`` (deg/s).

    A run of fast velocity samples k..m covers the movement from sample k-1 to sample m.
    """
    az, el, t = (np.asarray(v, dtype=float) for v in (az, el, t_ms))
    velocity = angular_velocity(az, el, t, max_gap_ms)
    fast = np.nan_to_num(velocity, nan=0.0) > velocity_threshold
    vectors = fick_to_vector(az, el)
    rows, k = [], 0
    while k < len(fast):
        if not fast[k]:
            k += 1
            continue
        m = k
        while m + 1 < len(fast) and fast[m + 1]:
            m += 1
        onset, offset = t[k - 1], t[m]
        amplitude = float(angle_between(vectors[[k - 1]], vectors[[m]])[0])
        rows.append([onset, offset, offset - onset, amplitude, float(np.nanmax(velocity[k : m + 1]))])
        k = m + 1
    return pd.DataFrame(rows, columns=SACCADE_COLUMNS)


def detect_fixations(
    az,
    el,
    t_ms,
    dispersion_threshold: float = 1.8,
    min_duration_ms: float = 100.0,
    max_gap_ms: float = 100.0,
) -> pd.DataFrame:
    """Fixations with the I-DT algorithm: windows of at least ``min_duration_ms`` whose dispersion
    (max - min azimuth + max - min elevation, in degrees) stays below ``dispersion_threshold``.
    """
    az, el, t = (np.asarray(v, dtype=float) for v in (az, el, t_ms))
    rows = []
    for start, stop in _valid_segments(az, el, t, max_gap_ms):
        seg_az = np.degrees(np.unwrap(np.radians(az[start:stop])))
        seg_el, seg_t = el[start:stop], t[start:stop]

        def dispersion(i: int, j: int) -> float:
            return np.ptp(seg_az[i : j + 1]) + np.ptp(seg_el[i : j + 1])

        i, n = 0, stop - start
        while i < n:
            j = int(np.searchsorted(seg_t, seg_t[i] + min_duration_ms, side="left"))
            if j >= n:
                break
            if dispersion(i, j) <= dispersion_threshold:
                while j + 1 < n and dispersion(i, j + 1) <= dispersion_threshold:
                    j += 1
                rows.append([
                    seg_t[i], seg_t[j], seg_t[j] - seg_t[i],
                    float(wrap_degrees(seg_az[i : j + 1].mean())), float(seg_el[i : j + 1].mean()), j - i + 1,
                ])
                i = j + 1
            else:
                i += 1
    return pd.DataFrame(rows, columns=FIXATION_COLUMNS)


def detect_events(
    eye: pd.DataFrame,
    az_col: str = "gaze_world_az",
    el_col: str = "gaze_world_el",
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run both detectors per trial. Returns (fixations, saccades), each with the trial columns."""
    fix_kwargs = {k: v for k, v in kwargs.items() if k in {"dispersion_threshold", "min_duration_ms", "max_gap_ms"}}
    sac_kwargs = {k: v for k, v in kwargs.items() if k in {"velocity_threshold", "max_gap_ms"}}
    fixations, saccades = [], []
    for trial, group in eye.sort_values("timestamp_ms").groupby(TRIAL_COLUMNS, sort=True):
        args = (group[az_col].to_numpy(), group[el_col].to_numpy(), group["timestamp_ms"].to_numpy())
        for table, found in ((fixations, detect_fixations(*args, **fix_kwargs)), (saccades, detect_saccades(*args, **sac_kwargs))):
            found.insert(0, "Condition", trial[2])
            found.insert(0, "Severity", trial[1])
            found.insert(0, "PID", trial[0])
            table.append(found)
    empty_fix = pd.DataFrame(columns=TRIAL_COLUMNS + FIXATION_COLUMNS)
    empty_sac = pd.DataFrame(columns=TRIAL_COLUMNS + SACCADE_COLUMNS)
    return (
        pd.concat(fixations, ignore_index=True) if fixations else empty_fix,
        pd.concat(saccades, ignore_index=True) if saccades else empty_sac,
    )


def summarize_events(eye: pd.DataFrame, fixations: pd.DataFrame, saccades: pd.DataFrame) -> pd.DataFrame:
    """One row per trial: valid recording time, event counts, rates per minute and medians."""
    valid = eye.dropna(subset=["gaze_world_az"])
    trials = valid.groupby(TRIAL_COLUMNS).agg(
        valid_samples=("timestamp_ms", "size"),
        start_ms=("timestamp_ms", "min"),
        end_ms=("timestamp_ms", "max"),
    )
    trials["recording_s"] = (trials["end_ms"] - trials["start_ms"]) / 1000.0
    total = eye.groupby(TRIAL_COLUMNS).size().rename("samples")
    trials = trials.join(total)
    trials["valid_fraction"] = trials["valid_samples"] / trials["samples"]

    fix = fixations.groupby(TRIAL_COLUMNS).agg(
        fixation_count=("duration_ms", "size"), fixation_duration_median_ms=("duration_ms", "median")
    )
    sac = saccades.groupby(TRIAL_COLUMNS).agg(
        saccade_count=("duration_ms", "size"),
        saccade_duration_median_ms=("duration_ms", "median"),
        saccade_amplitude_median_deg=("amplitude_deg", "median"),
    )
    summary = trials.join(fix).join(sac)
    for name in ("fixation_count", "saccade_count"):
        summary[name] = summary[name].fillna(0).astype(int)
    minutes = summary["recording_s"] / 60.0
    summary["fixation_rate_per_min"] = summary["fixation_count"] / minutes
    summary["saccade_rate_per_min"] = summary["saccade_count"] / minutes
    return summary.drop(columns=["start_ms", "end_ms"]).reset_index()
