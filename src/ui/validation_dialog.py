"""Fixed-model independent validation: collection never changes model parameters."""

from __future__ import annotations

import random
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QVBoxLayout

from ..calibration import CalibrationSample
from .calibration_dialog import CalibrationCanvas

# Disjoint from all 9 training and 4 calibration-validation targets.
VALIDATION_TARGETS = [(x, y) for y in (0.35, 0.50, 0.65) for x in (0.20, 0.35, 0.65, 0.80)]


class IndependentValidationDialog(QDialog):
    def __init__(self, provider, screen_geometry, *, synthetic=False, seed=2026, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Validação independente — modelo fixo")
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setGeometry(screen_geometry)
        self.canvas = CalibrationCanvas(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        self.targets = list(VALIDATION_TARGETS)
        random.Random(seed).shuffle(self.targets)
        self.seed = seed
        self.synthetic = synthetic
        self.samples = []
        self.index = -1
        self.started = 0.0
        self.collecting = False
        self.error_text = ""
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self.provider = provider
        provider.sample_ready.connect(self._sample)
        provider.error.connect(self._error)

    def run(self):
        self.showFullScreen()
        QTimer.singleShot(500, self._next)
        return self.exec()

    def _error(self, text):
        self.error_text = text
        self.reject()

    def _next(self):
        if not self.isVisible():
            return
        self.index += 1
        if self.index == len(self.targets):
            self.accept()
            return
        self.canvas.target_x, self.canvas.target_y = self.targets[self.index]
        self.canvas.stage_title = "Validação independente: olhe para o ponto"
        self.canvas.point_label = f"{self.index + 1}/{len(self.targets)} · Esc cancela"
        self.canvas.phase = "settle"
        self.canvas.accepted = 0
        self.canvas.repaint()
        self.started = time.monotonic()
        self.collecting = True
        self.timer.start()

    def _sample(self, sample):
        if sample.synthetic != self.synthetic or not self.collecting:
            return
        self.canvas.face_visible = sample.face_visible
        quality = sample.raw_quality if sample.raw_quality is not None else sample.quality
        elapsed = sample.t - self.started
        if sample.face_visible and sample.features and 0.6 <= elapsed <= 1.8 and quality >= 0.25:
            x, y = self.targets[self.index]
            self.samples.append(
                CalibrationSample(
                    tuple(sample.features), x, y, quality, 100 + self.index, sample.t, "independent"
                )
            )
            self.canvas.accepted += 1

    def _tick(self):
        elapsed = time.monotonic() - self.started
        self.canvas.phase = "collect" if elapsed >= 0.6 else "settle"
        self.canvas.progress = max(0, min(1, (elapsed - 0.6) / 1.2))
        self.canvas.update()
        if elapsed >= 1.8:
            self.collecting = False
            self.timer.stop()
            QTimer.singleShot(250, self._next)

    def done(self, result):
        self.timer.stop()
        self.collecting = False
        try:
            self.provider.sample_ready.disconnect(self._sample)
            self.provider.error.disconnect(self._error)
        except RuntimeError:
            pass
        super().done(result)
