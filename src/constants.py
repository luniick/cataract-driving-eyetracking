"""Study design constants."""

from __future__ import annotations

import numpy as np

# Simulated cataract severities used in the study, in percent.
SEVERITY_LEVELS: tuple[float, ...] = (0.0, 26.6, 53.3, 80.0)

# Lighting conditions as written in the session log, and their numeric codes.
CONDITION_CODES: dict[str, int] = {"daylight": 1, "nightlight": 0}

# Columns that identify one trial (one drive of one participant).
TRIAL_COLUMNS: list[str] = ["PID", "Severity", "Condition"]

# Boolean validity columns of the sensor recording. Missing values mean "not valid".
SENSOR_BOOL_COLUMNS: list[str] = [
    "isCombinedEyeGazeRayValid",
    "isLeftEyeGazeRayValid",
    "isRightEyeGazeRayValid",
    "leftEyeOpennessReadSuccess",
    "rightEyeOpennessReadSuccess",
    "left_pupil_posn_valid",
    "right_pupil_posn_valid",
    "handbrake_input",
]

# Post-process parameters of the cataract filter (thesis, Table 3.1):
# value at severity 0 and value at severity 1 (100 %).
FILTER_RANGES: dict[str, tuple[float, float]] = {
    "DepthOfFieldDistance": (500.0, 20.0),
    "DepthOfFieldRegion": (200.0, 5.0),
    "DepthOfFieldBlurSize": (0.0, 20.0),
    "ColorSaturation_R": (1.0, 1.0),
    "ColorSaturation_G": (1.0, 0.7),
    "ColorSaturation_B": (1.0, 0.7),
    "ColorTemperature": (6500.0, 7600.0),
    "BloomIntensity": (1.0, 6.0),
    "ExposureBias": (0.0, -2.5),
    "FilmContrast": (1.0, 0.4),
}


def filter_parameters(severity_percent: float) -> dict[str, float]:
    """Return the filter parameters for one severity, interpolated linearly as in the Unreal actor."""
    s = float(np.clip(severity_percent / 100.0, 0.0, 1.0))
    params = {"Severity": float(severity_percent)}
    for name, (start, end) in FILTER_RANGES.items():
        params[name] = (1.0 - s) * start + s * end
    return params
