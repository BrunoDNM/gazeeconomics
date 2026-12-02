import json
import random
import sqlite3
from dataclasses import replace

import numpy as np
import pytest
from test_experiment_storage import make_record

from src.calibration import (
    GazeCalibrationModel,
    GazeSmoother,
    compute_metrics,
    train_calibration,
)
from src.demo import synthetic_features_for_target
from src.experiment import DEFAULT_CONFIGS, generate_trials
from src.filtering import ExponentialFilter, KalmanFilter, compare_smoothing
from src.models import GazeSample
from src.protocol import PROTOCOL, fingerprint, trial_quality
from src.research_cli import main
from src.statistics import analyze_choices, derive_trial
from src.storage import Storage, StorageError
from src.validation import compare_models, validate_fixed_model


@pytest.mark.parametrize("mutation", ["target", "features"])
def test_calibration_rejects_leakage_even_with_new_point_ids(calibration, mutation):
    sample = calibration.validation_samples[0]
    if mutation == "target":
        sample = replace(sample, target_x=0.1, target_y=0.1, point_index=999)
    else:
        sample = replace(sample, features=calibration.train_samples[0].features)
    with pytest.raises(ValueError, match="Vazamento"):
        train_calibration(calibration.train_samples, [sample] + calibration.validation_samples[1:])


def test_raw_error_is_not_improved_by_clipping(calibration):
    model = replace(
        calibration.model,
        coef_x=np.zeros(17),
        coef_y=np.zeros(17),
        intercept_x=1.5,
        intercept_y=0.5,
    )
    s = replace(calibration.validation_samples[0], target_x=0.9, target_y=0.5)
    assert model.predict_raw(s.features) == (1.5, 0.5)
    assert model.predict(s.features) == (1.0, 0.5, 0.0)
    raw = compute_metrics([model.predict_raw(s.features)], [s], 1440, 900, "test")
    clipped = compute_metrics([(1.0, 0.5)], [s], 1440, 900, "test")
    assert raw.mae_px > clipped.mae_px * 5


@pytest.mark.parametrize("mutation", ["zero_scale", "nan_coef", "schema"])
def test_untrusted_model_json_rejected(calibration, mutation):
    data = calibration.model.to_dict()
    if mutation == "zero_scale":
        data["scale"][0] = 0
    elif mutation == "nan_coef":
        data["coef_x"][0] = float("nan")
    else:
        data["feature_names"][0] = "wrong"
    with pytest.raises(ValueError):
        GazeCalibrationModel.from_dict(data)


def test_validation_metrics_require_matching_rows(calibration):
    with pytest.raises(ValueError):
        compute_metrics([(0.5, 0.5)], calibration.validation_samples, 1440, 900, "test")


def test_repeated_frames_at_one_point_are_not_independent_validation(calibration):
    result = train_calibration(calibration.train_samples, calibration.validation_samples[:14])
    assert result.metrics.kind == "cross_validation"


def test_independent_fixed_model_reports_regions_and_rejects_overlap(calibration):
    before = calibration.model.to_json()
    report = validate_fixed_model(
        calibration.model, calibration.train_samples, calibration.validation_samples
    )
    assert report["pilot_validation_pass"]
    assert report["regions"]["left"]["n"] == 28
    assert len(report["points"]) == 4
    assert report["metrics"]["mae_px"] > 0
    assert calibration.model.to_json() == before
    with pytest.raises(ValueError, match="Vazamento"):
        validate_fixed_model(
            calibration.model, calibration.train_samples, calibration.train_samples
        )


def test_model_selection_does_not_use_test_targets(calibration):
    # Changing held-out labels (while keeping targets disjoint) must not select another model.
    a = compare_models(calibration.train_samples, calibration.validation_samples, 1440, 900)
    altered = [replace(s, target_x=s.target_x + 0.015) for s in calibration.validation_samples]
    b = compare_models(calibration.train_samples, altered, 1440, 900)
    assert a["selected_by_training_cv_only"] == b["selected_by_training_cv_only"]
    assert a["models"].keys() == {"ridge", "polynomial_ridge", "random_forest"}
    for name in a["models"]:
        assert (
            a["models"][name]["train_group_cv_mean_px"]
            == b["models"][name]["train_group_cv_mean_px"]
        )


@pytest.mark.parametrize("factory", [ExponentialFilter, KalmanFilter, GazeSmoother])
def test_filters_reset_after_gap_or_clock_reversal(factory):
    f = factory()
    f.update(0.2, 0.2, 1)
    f.update(0.8, 0.8, 1.03)
    assert f.update(0.7, 0.7, 2) == (0.7, 0.7)
    assert f.update(0.1, 0.1, 1) == (0.1, 0.1)


def test_smoothing_benchmark_separates_jitter_from_step_lag(calibration):
    samples = calibration.validation_samples
    report = compare_smoothing(
        [calibration.model.predict_raw(s.features) for s in samples], samples, 1440, 900
    )
    filters = report["filters"]
    assert filters["raw"]["synthetic_step_90pct_lag_s"] == 0
    assert filters["exponential_tau_100ms"]["synthetic_step_90pct_lag_s"] > 0
    assert (
        filters["exponential_tau_100ms"]["stationary_jitter_rms_px"]
        < filters["raw"]["stationary_jitter_rms_px"]
    )


def test_factorial_balance_random_order_and_variance():
    a = generate_trials(rng=random.Random(3))
    b = generate_trials(rng=random.Random(4))
    assert [t.safe.amount for t in a] != [t.safe.amount for t in b]
    assert sum(t.risky.expected_value > t.safe.expected_value for t in a) == 6
    assert sum(t.safe_on_left for t in a) == 6
    assert all(t.safe.variance == 0 and t.risky.variance > 0 for t in a)
    assert len(DEFAULT_CONFIGS) == 12


def test_quality_exclusions_are_choice_blind():
    kw = dict(
        duration_s=1.0,
        temporal_coverage=0.9,
        max_gap_s=0.1,
        validation_ok=True,
        delivery_p95_s=0.02,
    )
    assert trial_quality(**kw) == []
    assert "temporal_coverage" in trial_quality(**dict(kw, temporal_coverage=0.2))
    assert "independent_validation" in trial_quality(**dict(kw, validation_ok=False))


def test_trial_provenance_raw_samples_and_validation_roundtrip(storage, session, calibration):
    cid = storage.save_calibration(session.session_id, calibration)
    report = validate_fixed_model(
        calibration.model, calibration.train_samples, calibration.validation_samples
    )
    vid = storage.save_validation(cid, calibration.validation_samples, report)
    assert storage.latest_validation(cid)[0] == vid
    record = make_record(session)
    record.calibration_id = cid
    record.research_metadata = {"protocol_sha256": fingerprint(PROTOCOL), "validation": report}
    for p in record.gaze_points:
        p.raw_x, p.raw_y = p.x, p.y
        p.processing_latency_s = 0.01
        p.delivery_latency_s = 0.02
        p.head_pose = (1.0, 2.0, 3.0)
    storage.save_trial(record)
    loaded = storage.load_trials(session.session_id)[0]
    assert loaded.calibration_id == cid
    assert loaded.research_metadata == record.research_metadata
    assert loaded.gaze_points == record.gaze_points
    row = derive_trial(loaded, session.participant_id)
    assert not row["eligible"] and "temporal_coverage" in row["exclusion_reasons"]
    assert row["longest_gap_s"] > 1
    storage.delete_session(session.session_id)
    assert storage._connection.execute("SELECT COUNT(*) FROM validation_runs").fetchone()[0] == 0


def test_storage_rejects_out_of_bounds_instead_of_losing_evidence(storage, session):
    record = make_record(session)
    record.gaze_points[0].x = 2
    with pytest.raises(StorageError, match="Coordenada"):
        storage.save_trial(record)
    assert storage.load_trials(session.session_id) == []


def test_old_records_are_flagged_not_assigned_current_calibration(storage, session):
    record = make_record(session)
    storage.save_trial(record)
    row = derive_trial(storage.load_trials(session.session_id)[0], session.participant_id)
    assert not row["eligible"]
    assert "missing_or_different_provenance" in row["exclusion_reasons"]


def test_migration_v1_preserves_records_and_is_idempotent(tmp_path):
    from src.storage import _SCHEMA

    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.executescript(_SCHEMA)
        conn.execute("PRAGMA user_version=1")
        conn.execute("INSERT INTO sessions VALUES ('s','p','now',NULL,0,'0.1',1440,900)")
    for _ in range(2):
        with Storage(path) as db:
            assert db.get_session("s").participant_id == "p"
            assert db._connection.execute("PRAGMA user_version").fetchone()[0] == 2
            assert db._connection.execute("SELECT consent_json FROM sessions").fetchone()[0] is None


def test_unknown_database_version_is_not_modified(tmp_path):
    path = tmp_path / "future.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA user_version=99")
    with pytest.raises(StorageError):
        Storage(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == []


def synthetic_choice_rows(n_participants=8, per_person=24):
    rng = np.random.default_rng(92)
    rows = []
    for p in range(n_participants):
        for t in range(per_person):
            ev = rng.normal() * 15
            gaze = rng.uniform(0.1, 0.9)
            chance = 1 / (1 + np.exp(-(0.04 * ev + 4 * (gaze - 0.5))))
            rows.append(
                {
                    "participant_id": f"SYN-{p}",
                    "session_id": f"s-{p}-{t % 2}",
                    "trial_id": f"{p}-{t}",
                    "choice": int(rng.random() < chance),
                    "status": "completed",
                    "synthetic": True,
                    "eligible": True,
                    "exclusion_reasons": "",
                    "delta_ev": ev,
                    "risky_variance": float(rng.uniform(100, 1000)),
                    "risky_probability": float(rng.choice([0.25, 0.5, 0.75])),
                    "risky_on_left": t % 2,
                    "trial_order": t,
                    "risky_dwell_share": gaze,
                    "fixation_difference": int(rng.integers(-3, 4)),
                }
            )
    return rows


def test_analysis_groups_all_sessions_by_participant_and_reports_intervals():
    result = analyze_choices(synthetic_choice_rows(), bootstrap=4)
    assert result["status"] == "computed"
    assert result["synthetic"]
    for fold in result["folds"]:
        assert set(fold["train_participants"]).isdisjoint(fold["test_participants"])
    assert len(result["oof_predictions"]) == 192
    assert len(result["improvement_cluster_bootstrap_95ci"]) == 2
    assert len(result["models"]["economic_gaze"]["coefficient_cluster_bootstrap_95ci"]) == 7
    assert result["models"]["economic_gaze"]["held_out"]["brier"] >= 0


def test_analysis_reports_insufficient_data_and_rejects_mixed_modes():
    assert analyze_choices([])["status"] == "insufficient_data"
    rows = synthetic_choice_rows()
    rows[0]["synthetic"] = False
    with pytest.raises(ValueError, match="Separe"):
        analyze_choices(rows)


def test_individual_effects_only_with_enough_participants_and_trials():
    result = analyze_choices(synthetic_choice_rows(30, 20), bootstrap=1)
    assert "individual_effects" in result["models"]
    assert result["models"]["individual_effects"]["held_out"]["log_loss"] > 0


def test_export_and_analysis_cli_are_separate_real_synthetic(
    tmp_path, storage, session, calibration
):
    storage.save_calibration(session.session_id, calibration)
    storage.save_trial(make_record(session))
    out = tmp_path / "export"
    main(["export", "--db", str(storage.db_path), "--output", str(out), "--synthetic"])
    assert (out / "trials.csv").exists() and (out / "gaze.csv").exists()
    assert json.loads((out / "manifest.json").read_text())["synthetic"]
    report = tmp_path / "analysis.json"
    main(["analyze", "--db", str(storage.db_path), "--output", str(report), "--bootstrap", "1"])
    assert json.loads(report.read_text())["input_trials"] == 0
    assert json.loads(report.read_text())["status"] == "insufficient_data"


def test_independent_validation_ui_never_refits(app, calibration):
    from PySide6.QtCore import QRect
    from test_ui import Provider

    from src.ui.validation_dialog import VALIDATION_TARGETS, IndependentValidationDialog

    provider = Provider()
    dialog = IndependentValidationDialog(provider, QRect(0, 0, 1440, 900))
    dialog.show()
    app.processEvents()
    dialog._next()
    dialog.timer.stop()
    x, y = dialog.targets[0]
    provider.sample_ready.emit(
        GazeSample(
            dialog.started + 0.7,
            True,
            0.9,
            features=synthetic_features_for_target(x, y, random.Random(1)),
            raw_quality=0.9,
        )
    )
    assert len(dialog.samples) == 1 and dialog.samples[0].split == "independent"
    assert set(VALIDATION_TARGETS).isdisjoint(
        {
            (s.target_x, s.target_y)
            for s in calibration.train_samples + calibration.validation_samples
        }
    )
    assert not hasattr(dialog, "model")
    dialog.reject()
