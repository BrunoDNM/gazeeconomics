"""Background webcam processing thread."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Signal

from ..calibration import GazeCalibrationModel, GazeSmoother
from ..camera import Camera, CameraError
from ..eye_tracker import (
    EyeTracker,
    FeatureExtractionError,
    TrackingBackendError,
)
from ..models import GazeSample


class TrackingWorker(QThread):
    """Owns camera + MediaPipe so the UI thread stays responsive.

    The worker emits a ``GazeSample`` for every processed frame (including
    face-missing samples) and a preview frame for the UI.  Frames are never
    written to disk.
    """

    frame_ready = Signal(object)
    sample_ready = Signal(object)
    status_changed = Signal(str)
    error = Signal(str)

    def __init__(
        self,
        *,
        camera_index: int = 0,
        model_path: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.camera_index = camera_index
        self.model_path = model_path
        self._model: GazeCalibrationModel | None = None
        self._model_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._started_once = False

    def set_model(self, model: GazeCalibrationModel | None) -> None:
        with self._model_lock:
            self._model = model

    def stop(self) -> None:
        self._stop_event.set()
        self.requestInterruption()

    def run(self) -> None:  # noqa: C901
        if self._started_once:
            return
        self._started_once = True
        camera: Camera | None = None
        tracker: EyeTracker | None = None
        smoother = GazeSmoother()
        start = time.monotonic()
        frame_index = 0
        last_model = None
        try:
            if self._stop_event.is_set():
                return
            self.status_changed.emit("Abrindo webcam…")
            camera = Camera(index=self.camera_index, width=640, height=480, fps=30)
            camera.open()
            if self._stop_event.is_set():
                return
            self.status_changed.emit(
                "Preparando detector facial (o modelo pode ser baixado uma única vez)…"
            )
            tracker = EyeTracker(model_path=self.model_path, allow_download=True)
            self.status_changed.emit("Detector pronto. Procurando rosto…")
            while not self._stop_event.is_set():
                loop_start = time.monotonic()
                try:
                    frame = camera.read()
                    captured_at = time.monotonic()
                except CameraError as exc:
                    self.error.emit(str(exc))
                    break
                frame = cv2.flip(frame, 1)  # mirror: natural self-view
                frame_index += 1
                if frame_index % 2 == 0:
                    self.frame_ready.emit(frame)
                timestamp_ms = int((captured_at - start) * 1000)
                observation = None
                try:
                    observation = tracker.process(frame, timestamp_ms)
                except FeatureExtractionError:
                    observation = None
                except TrackingBackendError as exc:
                    self.error.emit(str(exc))
                    break

                with self._model_lock:
                    model = self._model

                if model is not last_model:
                    smoother.reset()
                    last_model = model
                now = captured_at
                raw_x = raw_y = None
                invalid_reason = "face_missing" if observation is None else "uncalibrated"
                if observation is None:
                    smoother.reset()
                    sample = GazeSample(
                        t=now,
                        face_visible=False,
                        quality=0.0,
                        x=None,
                        y=None,
                        raw_quality=0.0,
                    )
                else:
                    raw_quality = observation.raw_quality
                    x = y = None
                    confidence = 0.0
                    if model is not None and raw_quality >= 0.10:
                        try:
                            raw_x, raw_y = model.predict_raw(observation.features)
                            predicted_x, predicted_y, confidence = model.predict(
                                observation.features, base_quality=raw_quality
                            )
                            if confidence > 0:
                                x, y = smoother.update(predicted_x, predicted_y, now)
                                invalid_reason = None
                            else:
                                invalid_reason = (
                                    "prediction_out_of_bounds"
                                    if not (0 <= raw_x <= 1 and 0 <= raw_y <= 1)
                                    else "head_outside_calibration"
                                )
                                smoother.reset()
                        except (ValueError, FloatingPointError):
                            x = y = None
                            confidence = 0.0
                            smoother.reset()
                    elif raw_quality < 0.10:
                        invalid_reason = "low_geometry_quality"
                        smoother.reset()
                    sample = GazeSample(
                        t=now,
                        face_visible=True,
                        quality=confidence if model is not None else raw_quality,
                        x=x,
                        y=y,
                        features=observation.features,
                        raw_quality=raw_quality,
                        head_pose=observation.head_pose,
                        face_bbox=observation.face_bbox,
                    )
                sample.raw_x, sample.raw_y = raw_x, raw_y
                sample.processed_at = time.monotonic()
                sample.invalid_reason = invalid_reason
                self.sample_ready.emit(sample)

                elapsed = time.monotonic() - loop_start
                wait = max(0.0, (1.0 / 30.0) - elapsed)
                if wait and self._stop_event.wait(wait):
                    break
        except CameraError as exc:
            self.error.emit(
                f"{exc} No macOS, autorize a câmera em Ajustes do Sistema → "
                "Privacidade e Segurança → Câmera. Você também pode testar a "
                "interface com: python main.py --demo"
            )
        except TrackingBackendError as exc:
            self.error.emit(str(exc))
        except Exception as exc:  # defensive: a worker crash must not freeze the UI
            self.error.emit(f"Erro inesperado no rastreamento: {exc}")
        finally:
            if tracker is not None:
                tracker.close()
            if camera is not None:
                camera.close()
            self.status_changed.emit("Câmera parada")
