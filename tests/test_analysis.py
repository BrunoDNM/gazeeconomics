from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.analysis import (
    analyze_trial_gaze,
    assign_region,
    detect_fixations,
    dwell_times,
    summarize_trials,
)
from src.models import GazePoint

LEFT = (0.05, 0.2, 0.45, 0.8)
RIGHT = (0.55, 0.2, 0.95, 0.8)


def points(n=10, quality=0.9):
    return [GazePoint(i * 0.03, quality, 0.25, 0.5, "left") for i in range(n)]


@pytest.mark.parametrize(
    "xy,region",
    [
        ((0.2, 0.5), "left"),
        ((0.8, 0.5), "right"),
        ((0.5, 0.1), "center"),
        ((-1, 0.5), "off_screen"),
    ],
)
def test_regions(xy, region):
    assert assign_region(*xy, LEFT, RIGHT) == region


def test_attention_and_fixations_on_known_trace():
    metrics = analyze_trial_gaze(points(), LEFT, RIGHT)
    assert metrics.left_dwell_s == pytest.approx(0.27)
    assert metrics.total_fixations == metrics.left_fixations == 1
    assert metrics.high_quality_samples == 10
    assert metrics.quality_label == "boa"


def test_missing_and_low_quality_are_not_bridged():
    trace = points()
    trace[4] = GazePoint(0.12, 0)
    trace[7] = replace(trace[7], quality=0.1)
    assert dwell_times(trace, LEFT, RIGHT)["left"] == pytest.approx(0.15)
    assert detect_fixations(trace, LEFT, RIGHT) == []
    metrics = analyze_trial_gaze(trace, LEFT, RIGHT)
    assert metrics.face_missing_samples == 1
    assert metrics.usable_samples == 8


def test_large_gap_and_reversed_timestamps_break_fixations():
    trace = points(4) + [replace(p, t_offset=p.t_offset + 1) for p in points(4)]
    assert detect_fixations(trace, LEFT, RIGHT) == []
    trace = points(5) + points(5)
    assert len(detect_fixations(trace, LEFT, RIGHT)) == 2


def test_empty_and_invalid_data_have_no_attention():
    assert analyze_trial_gaze([], LEFT, RIGHT).quality_label == "insuficiente"
    invalid = [GazePoint(i * 0.03, 0.9, float("nan"), 0.5) for i in range(10)]
    assert dwell_times(invalid, LEFT, RIGHT)["left"] == 0
    assert detect_fixations(invalid, LEFT, RIGHT) == []


def test_even_median_and_choice_denominator():
    metric = analyze_trial_gaze([], LEFT, RIGHT)
    records = [
        SimpleNamespace(status="completed", chosen_kind=kind, decision_time_s=t, metrics=metric)
        for kind, t in [("safe", 1.0), ("risky", 3.0)]
    ]
    records.append(
        SimpleNamespace(status="timeout", chosen_kind=None, decision_time_s=None, metrics=metric)
    )
    summary = summarize_trials(records)
    assert summary.risky_frequency == 0.5
    assert summary.median_decision_time_s == 2
    assert summary.timed_out_trials == 1
