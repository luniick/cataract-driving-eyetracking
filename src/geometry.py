"""Vector geometry in the Unreal Engine convention used by CARLA and DReyeVR.

Unreal axes: X forward, Y right, Z up. Unreal stores transforms for row vectors, so a direction
``v`` in HMD coordinates is ``v_world = [v, 0] @ M`` (``M`` = the recorded ``hmdL2W`` matrix,
``hmdL2W_m{row}{col}``). On the pilot recordings, ``[1, 0, 0, 0] @ M`` reproduces the recorded
``hmdWorldForward`` exactly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

L2W_COLUMNS = [f"hmdL2W_m{row}{col}" for row in range(4) for col in range(4)]


def l2w_matrices(frame: pd.DataFrame) -> np.ndarray:
    """Return the n x 4 x 4 local-to-world matrices stored in the HMD columns."""
    return frame[L2W_COLUMNS].to_numpy(dtype=float).reshape(-1, 4, 4)


def local_to_world(directions: np.ndarray, matrices: np.ndarray) -> np.ndarray:
    """Rotate n x 3 directions from HMD to world coordinates (row-vector convention, no translation)."""
    directions = np.asarray(directions, dtype=float)
    homogeneous = np.concatenate([directions, np.zeros((len(directions), 1))], axis=1)
    return np.einsum("ni,nij->nj", homogeneous, matrices)[:, :3]


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Unit vectors; zero-length or non-finite rows become NaN."""
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = vectors / norms
    unit[~np.isfinite(norms[..., 0]) | (norms[..., 0] == 0)] = np.nan
    return unit


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between row vectors of ``a`` and ``b`` (NaN for zero-length vectors)."""
    cos = np.sum(normalize(a) * normalize(b), axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def vector_to_fick(x, y, z) -> tuple[np.ndarray, np.ndarray]:
    """Fick angles in degrees for X-forward, Y-right, Z-up: azimuth (positive = right) and elevation
    (positive = up). Zero vectors give NaN.
    """
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    zero = (x == 0) & (y == 0) & (z == 0)
    azimuth = np.degrees(np.arctan2(y, x))
    elevation = np.degrees(np.arctan2(z, np.hypot(x, y)))
    azimuth = np.where(zero, np.nan, azimuth)
    elevation = np.where(zero, np.nan, elevation)
    return azimuth, elevation


def fick_to_vector(azimuth, elevation) -> np.ndarray:
    """Inverse of :func:`vector_to_fick` (unit vectors, n x 3)."""
    az, el = np.radians(np.asarray(azimuth, dtype=float)), np.radians(np.asarray(elevation, dtype=float))
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1)


def wrap_degrees(angles) -> np.ndarray:
    """Wrap angles to [-180, 180)."""
    return (np.asarray(angles, dtype=float) + 180.0) % 360.0 - 180.0


def quaternion_step_angle(quaternions: np.ndarray) -> np.ndarray:
    """Rotation angle in degrees between consecutive quaternions (rows w, x, y, z).

    Uses ``|q1 . q2|`` because q and -q are the same rotation, so a sign flip is not a 360-degree
    jump. The first row is NaN.
    """
    q = np.asarray(quaternions, dtype=float)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    dots = np.abs(np.sum(q[1:] * q[:-1], axis=1))
    steps = np.degrees(2.0 * np.arccos(np.clip(dots, -1.0, 1.0)))
    return np.concatenate([[np.nan], steps])
