import time
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QObject, QRect, Signal
from PySide6.QtTest import QTest

from src.experiment import DEFAULT_CONFIGS
from src.models import GazeSample
from src.ui.calibration_dialog import CalibrationDialog
from src.ui.demo_source import DemoGazeSource
from src.ui.experiment_window import ExperimentWindow
from src.ui.gaze_overlay import GazeTestOverlay
from src.ui.main_window import MainWindow
from src.ui.startup_dialog import StartupDialog
from src.ui.tracking_worker import TrackingWorker


class Provider(QObject):
    sample_ready = Signal(object)
    frame_ready = Signal(object)
    status_changed = Signal(str)
    error = Signal(str)


def test_startup_consent_and_demo_mode(app):
    dialog = StartupDialog(default_demo=True)
    assert dialog.demo_radio.isChecked()
    dialog.real_radio.setChecked(True)
    assert not dialog.demo_radio.isChecked()
    assert not dialog.is_synthetic
    dialog.demo_radio.setChecked(True)
    assert not dialog.real_radio.isChecked()
    assert not dialog.continue_button.isEnabled()
    dialog.consent.setChecked(True)
    assert dialog.continue_button.isEnabled()
    dialog._accept()
    assert dialog.is_synthetic
    assert dialog.participant_id


def test_main_window_demo_pages_render(app, storage, session):
    window = MainWindow(storage, session, QRect(0, 0, 1440, 900), is_synthetic=True)
    window.show()
    app.processEvents()
    assert window.active_calibration.is_synthetic
    for index in range(5):
        window._set_page(index)
        app.processEvents()
        assert not window.grab().isNull()
    # Storage belongs to the fixture; don't call MainWindow.closeEvent here.
    window.hide()
    window.deleteLater()


def test_demo_marker_and_loss_of_face(app, calibration):
    provider = DemoGazeSource(calibration.model, QRect(0, 0, 1440, 900))
    dialog = GazeTestOverlay(
        provider,
        calibration=calibration.metrics,
        screen_geometry=QRect(0, 0, 1440, 900),
        is_synthetic=True,
    )
    dialog.show()
    provider._tick()
    app.processEvents()
    assert dialog.marker.gaze is not None
    assert not dialog.grab().isNull()
    provider.sample_ready.emit(GazeSample(time.monotonic(), False, synthetic=True))
    assert dialog.marker.gaze is None
    assert not dialog.marker.face_visible
    dialog.reject()


def test_calibration_ignores_pause_and_stale_frames(app, calibration):
    provider = Provider()
    dialog = CalibrationDialog(provider, 1440, 900)
    dialog.show()
    features = calibration.train_samples[0].features
    dialog._face_visible = True
    dialog._begin_training()
    dialog._timer.stop()
    moment = dialog._collect_started + dialog._warmup + 0.1
    sample = GazeSample(moment, True, 0.9, features=features, raw_quality=0.9)
    provider.sample_ready.emit(sample)
    assert len(dialog.training_samples) == 1
    dialog._collecting = False
    provider.sample_ready.emit(sample)
    assert len(dialog.training_samples) == 1
    dialog._collecting = True
    provider.sample_ready.emit(replace(sample, t=dialog._collect_started - 0.1))
    assert len(dialog.training_samples) == 1
    dialog.reject()
    dialog._start_current_point()
    assert not dialog._timer.isActive()


def test_full_choice_flow_repeat_and_timeout(app, storage, session, calibration):
    storage.save_calibration(session.session_id, calibration)
    provider = Provider()
    stored = storage.get_active_calibration(session.session_id)
    for iteration in range(2):
        dialog = ExperimentWindow(
            provider,
            storage,
            session.session_id,
            stored,
            is_synthetic=True,
            configs=DEFAULT_CONFIGS[:2],
            screen_geometry=QRect(0, 0, 1440, 900),
        )
        dialog.show()
        app.processEvents()
        dialog._start_experiment()
        dialog._fixation_timer.stop()
        for index in range(2):
            dialog._show_choice()
            QTest.qWait(85)
            assert dialog._recording
            x0, y0, x1, y1 = dialog._recorder.left_rect
            assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
            start = dialog._trial_start_monotonic
            provider.sample_ready.emit(
                GazeSample(start + 0.001, True, 0.9, (x0 + x1) / 2, (y0 + y1) / 2, synthetic=True)
            )
            provider.sample_ready.emit(GazeSample(start + 0.002, False, synthetic=True))
            dialog._make_choice("left" if index == 0 else None, timeout=index == 1)
            dialog._feedback_timer.stop()
            dialog._next_fixation()
            dialog._fixation_timer.stop()
        assert dialog._finished
        dialog.reject()
    records = storage.load_trials(session.session_id)
    assert [r.trial.index for r in records] == [1, 2, 3, 4]
    assert [r.status for r in records] == ["completed", "timeout"] * 2
    assert all(len(r.gaze_points) == 2 for r in records)
    assert all(r.calibration_id == stored.calibration_id for r in records)
    assert all(len(r.research_metadata["source_sha256"]) == 64 for r in records)
    assert all(
        r.research_metadata["onset_monotonic"] < r.research_metadata["choice_monotonic"]
        for r in records
    )


def test_worker_stops_predictions_on_face_loss(app, monkeypatch, calibration):
    import src.ui.tracking_worker as module
    from src.eye_tracker import FaceObservation

    observations = iter(
        [FaceObservation(calibration.train_samples[0].features, 0.9, None, None), None]
    )
    released = []

    class Camera:
        def __init__(self, **kwargs):
            pass

        def open(self):
            pass

        def read(self):
            return np.zeros((480, 640, 3), dtype=np.uint8)

        def close(self):
            released.append("camera")

    class Tracker:
        def __init__(self, **kwargs):
            pass

        def process(self, frame, timestamp):
            return next(observations)

        def close(self):
            released.append("tracker")

    monkeypatch.setattr(module, "Camera", Camera)
    monkeypatch.setattr(module, "EyeTracker", Tracker)
    worker = TrackingWorker()
    worker.set_model(calibration.model)
    samples = []

    def receive(sample):
        samples.append(sample)
        if len(samples) == 2:
            worker.stop()

    worker.sample_ready.connect(receive)
    worker.run()  # Deterministic worker core without touching physical hardware.
    assert samples[0].has_gaze
    assert not samples[1].face_visible
    assert samples[1].x is None and samples[1].y is None and samples[1].quality == 0
    assert released == ["tracker", "camera"]
