"""Generate a small fake study in the same file format as the real recordings.

The study data cannot be published, so the tests and the notebooks run on this synthetic data.
Nothing here is derived from participant data: the values are random, with a few built-in effects
(pupil size and fixation duration grow with severity and at night) to check that the analysis
recovers them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .constants import SEVERITY_LEVELS
from .geometry import fick_to_vector

SEVERITY_TEXT = {0.0: "0%", 26.6: "26,6%", 53.3: "53,3%", 80.0: "80%"}


def _timestamps(start_ms: float, end_ms: float, mean_dt: float, rng) -> np.ndarray:
    n = int((end_ms - start_ms) / mean_dt) + 2
    steps = rng.uniform(0.8 * mean_dt, 1.2 * mean_dt, n)
    t = start_ms + np.cumsum(steps)
    return np.round(t[t < end_ms]).astype(np.int64)


def _eye_in_head(t: np.ndarray, fixation_ms: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-constant gaze (fixations) with instantaneous jumps (saccades), in degrees."""
    az, el = np.empty(len(t)), np.empty(len(t))
    i, cur_az, cur_el = 0, 0.0, 0.0
    while i < len(t):
        duration = rng.lognormal(np.log(fixation_ms), 0.35)
        j = int(np.searchsorted(t, t[i] + duration))
        az[i:j] = cur_az + rng.normal(0, 0.1, j - i)
        el[i:j] = cur_el + rng.normal(0, 0.1, j - i)
        amplitude, direction = rng.uniform(4, 12), rng.uniform(0, 2 * np.pi)
        cur_az = float(np.clip(cur_az + amplitude * np.cos(direction), -20, 20))
        cur_el = float(np.clip(cur_el + amplitude * np.sin(direction), -10, 10))
        i = max(j, i + 1)
    return az, el


def _head_frame(yaw: np.ndarray, pitch: np.ndarray, origin: np.ndarray) -> dict[str, np.ndarray]:
    """Unreal-style local-to-world matrices (row vectors) and quaternions for a head without roll."""
    psi, theta = np.radians(yaw), np.radians(pitch)
    forward = fick_to_vector(yaw, pitch)
    right = np.stack([-np.sin(psi), np.cos(psi), np.zeros_like(psi)], axis=1)
    up = np.stack([-np.sin(theta) * np.cos(psi), -np.sin(theta) * np.sin(psi), np.cos(theta)], axis=1)
    m = np.zeros((len(yaw), 4, 4))
    m[:, 0, :3], m[:, 1, :3], m[:, 2, :3], m[:, 3, :3], m[:, 3, 3] = forward, right, up, origin, 1.0
    quat_xyzw = Rotation.from_matrix(np.transpose(m[:, :3, :3], (0, 2, 1))).as_quat()
    return {"matrix": m, "forward": forward, "quat_wxyz": quat_xyzw[:, [3, 0, 1, 2]]}


def _vector_text(values: np.ndarray) -> list[str]:
    return ["[" + "  ".join(f"{v:.8f}" for v in row) + "]" for row in values]


def make_study(
    out_dir: str | Path,
    n_participants: int = 4,
    following_s: float = 20.0,
    parking_s: float = 8.0,
    seed: int = 0,
) -> Path:
    """Write ``session.log``, ``CustomHMDData_*.csv`` and ``sensordata_*.csv`` to ``out_dir``."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines, hmd_parts, sensor_parts = [], [], []
    clock_s = 1_733_000_000
    for p in range(1, n_participants + 1):
        pupil_offset = rng.normal(0, 0.3)
        cells = [(s, c) for s in SEVERITY_LEVELS for c in ("daylight", "nightlight")]
        for idx in rng.permutation(len(cells)):
            severity, condition = cells[idx]
            night = condition == "nightlight"
            start_s, end_s = clock_s, clock_s + int(following_s + parking_s)
            log_lines.append(f"{start_s} INFO root: Starting scenario with {p} severity {SEVERITY_TEXT[severity]} {condition}")
            log_lines.append(f"{end_s} INFO root: Finishing scenario")

            # HMD: recorded the whole time, including 10 s before and after the trial
            t_hmd = _timestamps((start_s - 10) * 1000, (end_s + 10) * 1000, 40.0, rng)
            seconds = (t_hmd - t_hmd[0]) / 1000.0
            car_yaw = rng.uniform(-180, 180) + 3.0 * seconds
            yaw = car_yaw + 5 * np.sin(seconds / 3.0)
            pitch = 2 * np.sin(seconds / 5.0)
            origin = np.stack([0.1 * np.sin(seconds), 0.1 * np.cos(seconds), 1.2 + 0.01 * seconds], axis=1)
            head = _head_frame(yaw, pitch, origin)
            hmd = {"Timestamp": t_hmd}
            for axis, i in zip("XYZ", range(3)):
                hmd[f"hmdWorldOrigin_{axis}"] = origin[:, i]
            for axis, i in zip("XYZ", range(3)):
                hmd[f"hmdWorldForward_{axis}"] = head["forward"][:, i]
            for axis, i in zip("WXYZ", range(4)):
                hmd[f"hmdWorldQuaternion_{axis}"] = head["quat_wxyz"][:, i]
            hmd["headVel_Az"] = rng.normal(0, 0.6, len(t_hmd))
            hmd["headVel_Pol"] = rng.normal(1, 0.4, len(t_hmd))
            for r in range(4):
                for c in range(4):
                    hmd[f"hmdL2W_m{r}{c}"] = head["matrix"][:, r, c]
            hmd_parts.append(pd.DataFrame(hmd))

            # Sensor: only during the following task (first part of the trial)
            t_s = _timestamps(start_s * 1000, (start_s + following_s) * 1000, 35.0, rng)
            fixation_ms = 250 * (1 + 0.004 * severity) * (1.15 if night else 1.0)
            eye_az, eye_el = _eye_in_head(t_s, fixation_ms, rng)
            # head yaw/pitch at the sensor times; gaze = head direction + eye-in-head offset
            local = fick_to_vector(eye_az, eye_el)
            left = fick_to_vector(eye_az + 0.8, eye_el)
            right = fick_to_vector(eye_az - 0.8, eye_el)
            valid = rng.random(len(t_s)) > 0.03
            for vec in (local, left, right):
                vec[~valid] = 0.0
            pupil = 3.5 + 0.8 * night + 0.01 * severity + pupil_offset + rng.normal(0, 0.15, len(t_s))
            n = len(t_s)
            sensor = {
                "Timestamp": t_s,
                "brake_input": rng.uniform(0, 0.3, n) * (1 + night),
                "camera_location": _vector_text(rng.normal(0, 2, (n, 3))),
                "camera_rotation": _vector_text(rng.normal(0, 10, (n, 3))),
                "current_gear_input": rng.integers(1, 4, n),
                "focus_actor_dist": rng.uniform(1, 50, n),
                "focus_actor_name": rng.choice(["Car_1", "Road_2", "Building_7"], n),
                "focus_actor_pt": _vector_text(rng.normal(0, 1000, (n, 3))),
                "frame": np.arange(n),
                "frame_number": np.arange(n),
                "frameSequence": np.arange(n),
            }
            for name, vec in (("combinedEye", local), ("leftEye", left), ("rightEye", right)):
                for axis, i in zip("XYZ", range(3)):
                    sensor[f"{name}LocalForward_{axis}"] = vec[:, i]
            sensor["isCombinedEyeGazeRayValid"] = valid
            sensor["isLeftEyeGazeRayValid"] = valid
            sensor["isRightEyeGazeRayValid"] = valid
            sensor["gaze_vergence"] = rng.uniform(5, 60, n)
            sensor["handbrake_input"] = False
            sensor["leftEyePupilDiameter"] = np.where(valid, pupil, -1.0)
            sensor["rightEyePupilDiameter"] = np.where(valid, pupil + 0.05, -1.0)
            sensor["left_pupil_posn_valid"] = valid
            sensor["right_pupil_posn_valid"] = valid
            sensor["leftEyeOpennessReadSuccess"] = valid
            sensor["rightEyeOpennessReadSuccess"] = valid
            sensor["steering_input"] = rng.normal(0, 0.1, n)
            sensor["throttle_input"] = rng.uniform(0.2, 0.7, n)
            positions = rng.normal(0, 200, (n, 3))
            sensor["transform"] = [
                f"[array([{a:.8e}, {b:.8e}, {c:.8e}]), array([  0., 180.,   0.])]" for a, b, c in positions
            ]
            sensor_parts.append(pd.DataFrame(sensor))
            clock_s = end_s + 40

    (out_dir / "session.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    hmd_all, sensor_all = pd.concat(hmd_parts, ignore_index=True), pd.concat(sensor_parts, ignore_index=True)
    half_h, half_s = len(hmd_all) // 2, len(sensor_all) // 2
    hmd_all.iloc[:half_h].to_csv(out_dir / "CustomHMDData_1.csv", index=False)
    hmd_all.iloc[half_h:].to_csv(out_dir / "CustomHMDData_2.csv", index=False)
    sensor_all.iloc[:half_s].to_csv(out_dir / "sensordata_1.csv", index=False)
    sensor_all.iloc[half_s:].to_csv(out_dir / "sensordata_2.csv", index=False)
    return out_dir
