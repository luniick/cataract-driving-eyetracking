import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from cataract_eyetracking.events import angular_velocity, detect_events, detect_fixations, detect_saccades
from cataract_eyetracking.geometry import (
    angle_between,
    fick_to_vector,
    local_to_world,
    quaternion_step_angle,
    vector_to_fick,
    wrap_degrees,
)
from cataract_eyetracking.synthetic import _head_frame


def test_fick_angles_unreal_axes():
    az, el = vector_to_fick([1, 0, 0, 1, 0], [0, 1, 0, 0, 0], [0, 0, 1, 1, 0])
    assert az[:3] == pytest.approx([0, 90, 0])
    assert el[:4] == pytest.approx([0, 0, 90, 45])
    assert np.isnan(az[4]) and np.isnan(el[4])


def test_fick_round_trip():
    az, el = np.array([-170.0, -30, 0, 45, 179]), np.array([-60.0, -5, 0, 10, 80])
    back_az, back_el = vector_to_fick(*fick_to_vector(az, el).T)
    assert back_az == pytest.approx(az) and back_el == pytest.approx(el)


def test_angle_between_is_clipped_and_handles_zero_vectors():
    a = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 0], [1, 1e-9, 0]])
    b = np.array([[0, 1, 0], [-2, 0, 0], [1, 0, 0], [1, 0, 0]])
    angles = angle_between(a, b)
    assert angles[:2] == pytest.approx([90, 180])
    assert np.isnan(angles[2])
    assert angles[3] == pytest.approx(0, abs=1e-6)


def test_local_to_world_row_vector_convention_reproduces_head_forward():
    yaw, pitch = np.array([30.0, -120.0]), np.array([5.0, -10.0])
    head = _head_frame(yaw, pitch, np.zeros((2, 3)))
    forward_world = local_to_world(np.array([[1, 0, 0], [1, 0, 0]]), head["matrix"])
    assert forward_world == pytest.approx(head["forward"])
    # the column-vector product gives a different direction
    wrong = np.einsum("nij,j->ni", head["matrix"], [1, 0, 0, 0])[:, :3]
    assert not np.allclose(wrong, head["forward"])


def test_quaternions_of_synthetic_head_rotate_x_to_forward():
    head = _head_frame(np.array([70.0]), np.array([15.0]), np.zeros((1, 3)))
    w, x, y, z = head["quat_wxyz"][0]
    assert Rotation.from_quat([x, y, z, w]).apply([1, 0, 0]) == pytest.approx(head["forward"][0])


def test_quaternion_step_ignores_sign_flip():
    q = np.array([[1.0, 0, 0, 0], [-1.0, 0, 0, 0], [np.cos(np.radians(5)), 0, 0, np.sin(np.radians(5))]])
    steps = quaternion_step_angle(q)
    assert np.isnan(steps[0])
    assert steps[1:] == pytest.approx([0.0, 10.0], abs=1e-6)


def test_wrap_degrees():
    assert wrap_degrees([179 + 2, -181, 360]) == pytest.approx([-179, 179, 0])


def _scanpath(dt=35.0, fixation_ms=300.0, n_fix=12, jump=8.0, seed=1):
    """Known fixations separated by single-sample saccades of ``jump`` degrees."""
    rng = np.random.default_rng(seed)
    per_fix = int(fixation_ms // dt)
    az, el = [], []
    for k in range(n_fix):
        az += list(k * jump + rng.normal(0, 0.05, per_fix))
        el += list(rng.normal(0, 0.05, per_fix))
    t = np.arange(len(az)) * dt
    return np.array(az), np.array(el), t, per_fix


def test_detectors_recover_known_scanpath():
    az, el, t, per_fix = _scanpath()
    fixations = detect_fixations(az, el, t)
    saccades = detect_saccades(az, el, t)
    assert len(fixations) == 12
    assert fixations["duration_ms"].median() == pytest.approx((per_fix - 1) * 35.0)
    assert len(saccades) == 11
    assert saccades["amplitude_deg"].median() == pytest.approx(8.0, abs=0.3)
    assert saccades["duration_ms"].median() == pytest.approx(35.0)


def test_detectors_work_on_irregular_timestamps_and_gaps():
    az, el, t, _ = _scanpath()
    rng = np.random.default_rng(3)
    t = np.cumsum(rng.uniform(28, 42, len(t)))
    az[50:53] = np.nan  # blink
    velocity = angular_velocity(az, el, t)
    assert np.isnan(velocity[50:54]).all()
    fixations = detect_fixations(az, el, t)
    assert 11 <= len(fixations) <= 13
    assert (fixations["duration_ms"] >= 100).all()


def test_fixation_azimuth_wraps_around_180():
    t = np.arange(20) * 35.0
    az = np.where(np.arange(20) % 2 == 0, 179.8, -179.8)
    fixations = detect_fixations(az, np.zeros(20), t)
    assert len(fixations) == 1
    assert abs(fixations["az"].iloc[0]) == pytest.approx(180, abs=0.3)


def test_detect_events_labels_trials():
    az, el, t, _ = _scanpath()
    eye = pd.DataFrame({"PID": "1", "Severity": 26.6, "Condition": "daylight", "timestamp_ms": t, "gaze_world_az": az, "gaze_world_el": el})
    fixations, saccades = detect_events(eye)
    assert set(fixations["PID"]) == {"1"} and set(saccades["Severity"]) == {26.6}
