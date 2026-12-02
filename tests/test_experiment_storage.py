import random
import sqlite3
from dataclasses import replace

import pytest

from src.analysis import summarize_trials, trials_to_csv
from src.experiment import (
    Alternative,
    TrialGazeRecorder,
    finalize_trial,
    generate_trials,
)
from src.models import GazeSample
from src.storage import Storage, StorageError

LEFT = (0.05, 0.2, 0.45, 0.8)
RIGHT = (0.55, 0.2, 0.95, 0.8)


def make_record(session, index=1, side="left"):
    trial = replace(generate_trials(rng=random.Random(2))[0], index=index)
    recorder = TrialGazeRecorder(10, LEFT, RIGHT, is_synthetic=True)
    for i in range(10):
        recorder.add_sample(GazeSample(10 + i * 0.03, True, 0.9, 0.25, 0.5, synthetic=True))
    recorder.add_sample(GazeSample(10.3, False, synthetic=True))
    return finalize_trial(
        session_id=session.session_id,
        trial=trial,
        started_at="2026-11-04T12:00:00+00:00",
        ended_at="2026-11-04T12:00:02+00:00",
        start_monotonic=10,
        end_monotonic=12,
        recorder=recorder,
        chosen_side=side,
        is_synthetic=True,
    )


def test_balanced_random_sides_and_varied_lotteries():
    a = generate_trials(rng=random.Random(1))
    b = generate_trials(rng=random.Random(2))
    assert sum(t.safe_on_left for t in a) == len(a) // 2
    assert [t.safe_on_left for t in a] != [t.safe_on_left for t in b]
    assert len({t.risky.probability for t in a}) == 3
    assert all(t.left.kind != t.right.kind for t in a)


@pytest.mark.parametrize(
    "amount,probability", [(float("nan"), 0.5), (20, float("nan")), (-1, 0.5), (20, 2)]
)
def test_invalid_rewards(amount, probability):
    with pytest.raises(ValueError):
        Alternative("risky", amount, probability)


def test_recorder_rejects_mixed_data_and_stale_samples():
    recorder = TrialGazeRecorder(10, LEFT, RIGHT, is_synthetic=True)
    with pytest.raises(ValueError, match="misturadas"):
        recorder.add_sample(GazeSample(11, True, 0.9, 0.2, 0.5))
    recorder.add_sample(GazeSample(9, True, 0.9, 0.2, 0.5, synthetic=True))
    assert recorder.samples == []
    sample = GazeSample(11, True, 0.9, 0.2, 0.5, synthetic=True)
    recorder.add_sample(sample)
    recorder.add_sample(sample)
    assert len(recorder.finish()) == 1
    recorder.add_sample(replace(sample, t=12))
    assert len(recorder.samples) == 1


def test_roundtrip_calibration_recalibration_trials(storage, session, calibration):
    first = storage.save_calibration(session.session_id, calibration)
    second = storage.save_calibration(session.session_id, calibration)
    assert first != second
    assert storage.get_active_calibration(session.session_id).calibration_id == second
    assert storage.calibration_sample_count(first) == 254
    record = make_record(session)
    storage.save_trial(record)
    loaded = storage.load_trials(session.session_id)[0]
    assert loaded.trial == record.trial
    assert loaded.gaze_points == record.gaze_points
    assert loaded.metrics == record.metrics
    assert loaded.decision_time_s == 2
    assert loaded.chosen_kind == record.trial.left.kind
    assert "P-TEST" in trials_to_csv([loaded], {"participant": session.participant_id})
    # Persistence across independent connections, not just the original object.
    with Storage(storage.db_path) as reopened:
        assert len(reopened.load_trials(session.session_id)) == 1
        assert (
            reopened.get_active_calibration(session.session_id).model.to_json()
            == calibration.model.to_json()
        )


def test_cascade_delete_removes_all_session_data(storage, session, calibration):
    storage.save_calibration(session.session_id, calibration)
    storage.save_trial(make_record(session))
    assert storage.delete_session(session.session_id)
    assert storage.storage_stats() == dict(sessions=0, trials=0, gaze_points=0, calibrations=0)
    with sqlite3.connect(storage.db_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM calibration_samples").fetchone()[0] == 0
    assert not storage.delete_session(session.session_id)


def test_real_session_rejects_synthetic_records(storage, session, calibration):
    real = storage.create_session(
        "P-REAL", is_synthetic=False, screen_width=1440, screen_height=900
    )
    with pytest.raises(StorageError, match="misturad"):
        storage.save_calibration(real.session_id, calibration, is_synthetic=True)
    with pytest.raises(StorageError, match="sintética"):
        storage.save_trial(replace(make_record(session), session_id=real.session_id))


def test_timeouts_do_not_count_as_choices(storage, session):
    record = make_record(session, side=None)
    storage.save_trial(record)
    assert record.status == "timeout" and record.decision_time_s is None
    assert summarize_trials(storage.load_trials(session.session_id)).risky_frequency is None
