"""Per-sample eye and head metrics.

All angles are in degrees (the thesis reported radians for the IPA and theta angles).
Invalid samples (validity flag false, zero-length vectors, pupil diameter <= 0) become NaN instead
of entering the averages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import TRIAL_COLUMNS
from .geometry import (
    angle_between,
    l2w_matrices,
    local_to_world,
    quaternion_step_angle,
    vector_to_fick,
    wrap_degrees,
)


def _vectors(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    return frame[[f"{prefix}_X", f"{prefix}_Y", f"{prefix}_Z"]].to_numpy(dtype=float)


def _valid(frame: pd.DataFrame, flag: str) -> np.ndarray:
    if flag not in frame:
        return np.ones(len(frame), dtype=bool)
    return frame[flag].fillna(False).astype(bool).to_numpy()


def _mask(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float).copy()
    values[~valid] = np.nan
    return values


def _first_of_trial(frame: pd.DataFrame) -> np.ndarray:
    """True for the first sample of every trial (rows must be sorted by trial and time)."""
    keys = frame[TRIAL_COLUMNS].astype(str).agg("_".join, axis=1)
    return (keys != keys.shift()).to_numpy()


def eye_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Eye metrics of the following task, one row per sample.

    - ``gaze_world_az`` / ``gaze_world_el``: combined gaze in world coordinates (Fick angles)
    - ``eye_head_angle``: angle between combined gaze and head forward ("theta eye-head" in the thesis),
      both in world coordinates
    - ``binocular_angle``: angle between left and right gaze ("IPA" in the thesis)
    - ``left_eye_az`` / ``left_eye_el`` / ``right_eye_az`` / ``right_eye_el``: eye-in-head Fick angles
    - ``left_pupil`` / ``right_pupil``: pupil diameter in mm
    """
    combined_ok = _valid(frame, "isCombinedEyeGazeRayValid")
    left_ok = _valid(frame, "isLeftEyeGazeRayValid")
    right_ok = _valid(frame, "isRightEyeGazeRayValid")

    combined_local = _vectors(frame, "combinedEyeLocalForward")
    gaze_world = local_to_world(combined_local, l2w_matrices(frame))
    gaze_az, gaze_el = vector_to_fick(*gaze_world.T)
    head_forward = _vectors(frame, "hmdWorldForward")

    left_local = _vectors(frame, "leftEyeLocalForward")
    right_local = _vectors(frame, "rightEyeLocalForward")
    left_az, left_el = vector_to_fick(*left_local.T)
    right_az, right_el = vector_to_fick(*right_local.T)

    left_pupil = frame["leftEyePupilDiameter"].to_numpy(dtype=float)
    right_pupil = frame["rightEyePupilDiameter"].to_numpy(dtype=float)

    out = frame[TRIAL_COLUMNS + ["timestamp_ms"]].copy()
    out["gaze_world_az"] = _mask(gaze_az, combined_ok)
    out["gaze_world_el"] = _mask(gaze_el, combined_ok)
    out["eye_head_angle"] = _mask(angle_between(gaze_world, head_forward), combined_ok)
    out["binocular_angle"] = _mask(angle_between(left_local, right_local), left_ok & right_ok)
    out["left_eye_az"] = _mask(left_az, left_ok)
    out["left_eye_el"] = _mask(left_el, left_ok)
    out["right_eye_az"] = _mask(right_az, right_ok)
    out["right_eye_el"] = _mask(right_el, right_ok)
    out["left_pupil"] = _mask(left_pupil, left_pupil > 0)
    out["right_pupil"] = _mask(right_pupil, right_pupil > 0)
    return out


def head_metrics(frame: pd.DataFrame, max_gap_ms: float = 100.0) -> pd.DataFrame:
    """Head metrics, one row per sample. ``frame`` must be sorted by trial and time.

    - ``head_yaw`` / ``head_pitch``: head direction in world coordinates (Fick angles)
    - ``head_step_position``: distance moved since the previous sample (recording units)
    - ``head_step_rotation``: rotation since the previous sample, in degrees
    - ``head_step_yaw``: absolute change of yaw since the previous sample, in degrees
    - ``head_rotation_speed``: rotation per second (degrees/s), comparable across sampling rates

    Steps are NaN for the first sample of each trial and after gaps longer than ``max_gap_ms``, so no
    difference crosses two trials or a pause in the recording.
    """
    gap = np.diff(frame["timestamp_ms"].to_numpy(dtype=float), prepend=np.nan) > max_gap_ms
    first = _first_of_trial(frame) | gap
    yaw, pitch = vector_to_fick(*_vectors(frame, "hmdWorldForward").T)

    origin = _vectors(frame, "hmdWorldOrigin")
    step_position = np.concatenate([[np.nan], np.linalg.norm(np.diff(origin, axis=0), axis=1)])
    quats = frame[["hmdWorldQuaternion_W", "hmdWorldQuaternion_X", "hmdWorldQuaternion_Y", "hmdWorldQuaternion_Z"]]
    step_rotation = quaternion_step_angle(quats.to_numpy(dtype=float))
    step_yaw = np.abs(wrap_degrees(np.diff(yaw, prepend=np.nan)))

    out = frame[TRIAL_COLUMNS + ["timestamp_ms"]].copy()
    out["head_yaw"] = yaw
    out["head_pitch"] = pitch
    for name, values in {
        "head_step_position": step_position,
        "head_step_rotation": step_rotation,
        "head_step_yaw": step_yaw,
    }.items():
        values = np.asarray(values, dtype=float).copy()
        values[first] = np.nan
        out[name] = values
    dt_s = np.diff(frame["timestamp_ms"].to_numpy(dtype=float), prepend=np.nan) / 1000.0
    with np.errstate(divide="ignore", invalid="ignore"):
        out["head_rotation_speed"] = np.where(dt_s > 0, out["head_step_rotation"].to_numpy() / dt_s, np.nan)
    return out
