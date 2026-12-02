"""Synthetic gaze provider for webcam-free demonstration."""

from __future__ import annotations

import random
import time

import numpy as np
from PySide6.QtCore import QObject, QRect, QTimer, Signal
from PySide6.QtGui import QCursor

from ..calibration import GazeCalibrationModel, GazeSmoother
from ..demo import synthetic_features_observation
from ..models import GazeSample


class DemoGazeSource(QObject):
    """Simulates gaze with the mouse pointer and explicit synthetic data.

    When a calibration model is supplied, the synthetic eye features are fed
    through the real Ridge prediction path so the UI exercises calibration and
    confidence logic.  It still does not use a camera and is not evidence that
    real tracking works.
    """

    frame_ready = Signal(object)
    sample_ready = Signal(object)
    status_changed = Signal(str)
    error = Signal(str)

    def __init__(
        self,
        model: GazeCalibrationModel | None,
        screen_geometry: QRect,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._model = model
        self._screen = QRect(screen_geometry)
        self._rng = random.Random()
        self._smoother = GazeSmoother()
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._running = False

    def set_model(self, model: GazeCalibrationModel | None) -> None:
        self._model = model
        self._smoother.reset()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._smoother.reset()
        self._timer.start()
        self.status_changed.emit("Olhar sintético = posição do mouse · sem webcam")

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._timer.stop()
        self.status_changed.emit("Demonstração parada")

    def _tick(self) -> None:
        cursor = QCursor.pos()
        width = max(1, self._screen.width())
        height = max(1, self._screen.height())
        target_x = float(np.clip((cursor.x() - self._screen.x()) / width, 0.0, 1.0))
        target_y = float(np.clip((cursor.y() - self._screen.y()) / height, 0.0, 1.0))
        target_x = float(np.clip(target_x + self._rng.gauss(0.0, 0.0025), 0.0, 1.0))
        target_y = float(np.clip(target_y + self._rng.gauss(0.0, 0.0025), 0.0, 1.0))
        features, raw_quality = synthetic_features_observation(target_x, target_y, self._rng)
        now = time.monotonic()
        raw_x = raw_y = None
        if self._model is not None:
            try:
                raw_x, raw_y = self._model.predict_raw(features)
                predicted_x, predicted_y, confidence = self._model.predict(
                    features, base_quality=raw_quality
                )
                x, y = self._smoother.update(predicted_x, predicted_y, now)
            except (ValueError, FloatingPointError):
                x, y, confidence = target_x, target_y, raw_quality
        else:
            x, y, confidence = target_x, target_y, raw_quality
        self.sample_ready.emit(
            GazeSample(
                t=now,
                face_visible=True,
                quality=float(confidence),
                x=float(x),
                y=float(y),
                features=features,
                raw_quality=float(raw_quality),
                synthetic=True,
                raw_x=raw_x,
                raw_y=raw_y,
                processed_at=time.monotonic(),
            )
        )
