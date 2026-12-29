import numpy as np
import pandas as pd
import pytest

from cataract_eyetracking.constants import filter_parameters
from cataract_eyetracking.preprocessing import (
    assign_trials,
    clean_sensor_columns,
    clean_severity,
    encode_condition,
    merge_hmd_and_sensor,
    parse_numbers,
    parse_session_log,
    split_by_task,
    unique_timestamps,
)

LOG = [
    "1000 INFO root: Starting scenario with 7 severity 26,6% daylight",
    "1080 INFO root: Finishing scenario",
    "1200 INFO root: Starting scenario with 7 severity 80% nightlight",
    "1290 INFO root: Finishing scenario",
    "1400 INFO root: Starting scenario with 8 severity 0% daylight",
]


def test_parse_session_log_reads_trials_and_end_times():
    trials = parse_session_log(LOG)
    assert trials["PID"].tolist() == ["7", "7", "8"]
    assert trials["Condition"].tolist() == ["daylight", "nightlight", "daylight"]
    assert trials["Start_Timestamp"].tolist() == [1_000_000, 1_200_000, 1_400_000]
    assert trials["End_Timestamp"].iloc[:2].tolist() == [1_080_000, 1_290_000]
    assert np.isnan(trials["End_Timestamp"].iloc[2])


def test_clean_severity_handles_percent_comma_and_fractions():
    assert clean_severity(pd.Series(["26,6%", "53.3", "80%", "0 %", "abc"])).tolist()[:4] == [26.6, 53.3, 80.0, 0.0]
    assert np.isnan(clean_severity(pd.Series(["abc"])).iloc[0])
    assert clean_severity(pd.Series(["0.26", "0.53", "0.80"])).tolist() == [26.6, 53.3, 80.0]


def test_encode_condition_keeps_unknown_labels_missing():
    codes = encode_condition(pd.Series(["daylight", "Nightlight", "dusk"]))
    assert codes.iloc[0] == 1 and codes.iloc[1] == 0 and np.isnan(codes.iloc[2])


def test_unique_timestamps_only_moves_repeats():
    ts = pd.Series([100, 135, 135, 135, 170])
    out = unique_timestamps(ts, fps=30)
    assert out.tolist() == pytest.approx([100, 135, 135 + 1000 / 30, 135 + 2000 / 30, 170])


def test_assign_trials_uses_end_time_and_leaves_breaks_unlabelled():
    trials = parse_session_log(LOG)
    trials["Severity"] = clean_severity(trials["Severity"])
    samples = pd.DataFrame({"timestamp_ms": [999_000, 1_000_000, 1_079_999, 1_100_000, 1_250_000, 1_450_000]})
    out = assign_trials(samples, trials)
    assert out["PID"].tolist() == [None, "7", "7", None, "7", "8"]
    assert out["Severity"].tolist()[1:3] == [26.6, 26.6]
    assert out["Condition"].iloc[4] == "nightlight"


def _trial(frame):
    return frame.assign(PID="7", Severity=26.6, Condition="daylight")


def test_merge_matches_nearest_sensor_sample_within_tolerance():
    hmd = _trial(pd.DataFrame({"Timestamp": [0, 40, 80, 120], "timestamp_ms": [0.0, 40.0, 80.0, 120.0], "hmdWorldOrigin_X": [1, 2, 3, 4]}))
    sensor = _trial(pd.DataFrame({"Timestamp": [5, 70], "timestamp_ms": [5.0, 70.0], "throttle_input": [0.1, 0.2]}))
    merged = merge_hmd_and_sensor(hmd, sensor, tolerance_ms=15)
    assert merged["throttle_input"].tolist() == pytest.approx([0.1, np.nan, 0.2, np.nan], nan_ok=True)
    assert merged["sensor_matched"].tolist() == [True, False, True, False]
    assert merged["in_sensor_span"].tolist() == [True, True, True, False]
    assert {"PID", "Severity", "Condition"} <= set(merged.columns)
    assert not any(c.endswith(("_x", "_y")) for c in merged.columns)


def test_split_by_task_uses_marker_column_only():
    merged = pd.DataFrame({
        "in_sensor_span": [True, True, False],
        "throttle_input": [0.1, 0.2, np.nan],
        "focus_actor_name": ["Car", None, None],
    })
    following, parking = split_by_task(merged)
    assert len(following) == 2  # a missing focus actor does not move a row to the parking table
    assert len(parking) == 1 and "throttle_input" not in parking


@pytest.mark.parametrize(
    "text, expected",
    [
        ("[-16.02653885  12.45074081   2.90638137]", [-16.02653885, 12.45074081, 2.90638137]),
        ("[1.98656189 1.59384286 8.51608086]", [1.98656189, 1.59384286, 8.51608086]),
        ("X=1.5 Y=-2 Z=3e-2", [1.5, -2.0, 0.03]),
        ("[1 2]", [np.nan] * 3),
        (None, [np.nan] * 3),
    ],
)
def test_parse_numbers_vector3(text, expected):
    assert parse_numbers(text, 3) == pytest.approx(expected, nan_ok=True)


def test_clean_sensor_columns_parses_transform_and_flags():
    frame = pd.DataFrame({
        "transform": ["[array([-2.75213501e+02, -1.83202179e+02,  8.24286640e-02]), array([  0., 180.,   0.])]"],
        "camera_rotation": ["[-16.02653885  12.45074081   2.90638137]"],
        "isCombinedEyeGazeRayValid": [np.nan],
        "handbrake_input": ["False"],
    })
    out = clean_sensor_columns(frame)
    assert out["gaze_position_x"].iloc[0] == pytest.approx(-275.213501)
    assert out["gaze_rotation_yaw"].iloc[0] == 180.0
    assert out["camerarotation_x"].iloc[0] == pytest.approx(-16.02653885)
    assert not out["isCombinedEyeGazeRayValid"].iloc[0]
    assert not out["handbrake_input"].iloc[0]
    assert "transform" not in out


def test_filter_parameters_match_thesis_table():
    low, high = filter_parameters(0.0), filter_parameters(100.0)
    assert low["DepthOfFieldDistance"] == 500.0 and high["DepthOfFieldDistance"] == 20.0
    assert high["ExposureBias"] == -2.5 and high["FilmContrast"] == pytest.approx(0.4)
    assert filter_parameters(53.3)["BloomIntensity"] == pytest.approx(1.0 + 0.533 * 5.0)
