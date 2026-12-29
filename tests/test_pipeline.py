"""End-to-end run on synthetic recordings in the real file format."""

import numpy as np
import pandas as pd
import pytest

from cataract_eyetracking.events import detect_events, summarize_events
from cataract_eyetracking.metrics import eye_metrics, head_metrics
from cataract_eyetracking.preprocessing import (
    assign_trials,
    clean_sensor_columns,
    clean_severity,
    load_recordings,
    merge_hmd_and_sensor,
    parse_session_log,
    split_by_task,
)
from cataract_eyetracking.stats import participant_means, rm_anova
from cataract_eyetracking.synthetic import make_study


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    raw = make_study(tmp_path_factory.mktemp("raw"), n_participants=4, following_s=15, parking_s=6, seed=2)
    trials = parse_session_log(raw / "session.log")
    trials["Severity"] = clean_severity(trials["Severity"])
    hmd = assign_trials(load_recordings(sorted(raw.glob("CustomHMDData_*.csv"))), trials)
    sensor = assign_trials(load_recordings(sorted(raw.glob("sensordata_*.csv"))), trials)
    merged = merge_hmd_and_sensor(hmd, sensor)
    following, parking = split_by_task(merged)
    return trials, hmd, merged, clean_sensor_columns(following), parking


def test_trials_and_unlabelled_breaks(processed):
    trials, hmd, merged, *_ = processed
    assert len(trials) == 4 * 8
    assert hmd["PID"].isna().any()  # HMD samples between trials stay unlabelled
    assert merged.groupby(["PID", "Severity", "Condition"]).ngroups == 32


def test_tasks_are_separated(processed):
    *_, following, parking = processed
    assert following["sensor_matched"].mean() > 0.95
    assert len(parking) > 0 and "throttle_input" not in parking
    # synthetic trials: following task first, then parking; at most an edge sample before the sensor starts
    keys = ["PID", "Severity", "Condition"]
    span = following.groupby(keys)["timestamp_ms"].agg(["min", "max"])
    joined = parking.join(span, on=keys)
    inside = (joined["timestamp_ms"] > joined["min"]) & (joined["timestamp_ms"] < joined["max"])
    assert not inside.any()
    assert (parking.groupby(keys)["timestamp_ms"].median() > span["max"]).all()


def test_eye_metrics_are_plausible(processed):
    *_, following, _ = processed
    eye = eye_metrics(following)
    assert eye["eye_head_angle"].median() < 25  # synthetic gaze stays within ~22 degrees of the head
    assert eye["binocular_angle"].median() == pytest.approx(1.6, abs=0.1)
    assert (eye["left_pupil"].dropna() > 0).all()
    assert eye["gaze_world_az"].isna().mean() == pytest.approx(0.03, abs=0.02)


def test_events_and_head_metrics(processed):
    *_, following, parking = processed
    eye = eye_metrics(following)
    fixations, saccades = detect_events(eye)
    summary = summarize_events(eye, fixations, saccades)
    assert len(summary) == 32
    assert 150 < fixations["duration_ms"].median() < 700
    assert saccades["amplitude_deg"].median() > 3
    head = head_metrics(parking.sort_values(["PID", "Severity", "Condition", "timestamp_ms"]))
    assert head["head_step_rotation"].dropna().max() < 10
    assert head["head_step_yaw"].dropna().max() < 10
    # synthetic head: car turns at 3 deg/s plus a head oscillation of up to 1.7 deg/s
    assert 1 < head["head_rotation_speed"].median() < 5


def test_pupil_effect_is_recovered(processed):
    *_, following, _ = processed
    eye = eye_metrics(following)
    eye["Condition"] = eye["Condition"].map({"daylight": 1, "nightlight": 0})
    cells = participant_means(eye, "left_pupil")
    table, dropped = rm_anova(cells, "left_pupil")
    assert dropped == []
    assert table.loc["Condition", "Pr > F"] < 0.05
    night = cells[cells.Condition == 0]["left_pupil"].mean()
    day = cells[cells.Condition == 1]["left_pupil"].mean()
    assert night - day == pytest.approx(0.8, abs=0.2)
