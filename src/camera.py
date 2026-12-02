"""Thin OpenCV webcam wrapper.

Frames live only in memory.  Nothing in this module writes images or video.
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(
        self,
        index: int | None = None,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        if index is None:
            index = int(os.environ.get("GAZEEX_CAMERA_INDEX", "0"))
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self._capture: cv2.VideoCapture | None = None

    @property
    def is_open(self) -> bool:
        return bool(self._capture is not None and self._capture.isOpened())

    def open(self) -> None:
        if self.is_open:
            return
        # On macOS AVFoundation is the native backend.  Fall back to OpenCV's
        # automatic backend selection on other platforms / unusual installs.
        backends = []
        if sys.platform == "darwin" and hasattr(cv2, "CAP_AVFOUNDATION"):
            backends.append(cv2.CAP_AVFOUNDATION)
        backends.append(cv2.CAP_ANY)

        capture = None
        for backend in backends:
            candidate = cv2.VideoCapture(self.index, backend)
            if candidate.isOpened():
                capture = candidate
                break
            candidate.release()
        if capture is None:
            raise CameraError(
                "Não foi possível abrir a webcam. Verifique as permissões de "
                "câmera do macOS e se outro aplicativo está usando o dispositivo."
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, self.fps)
        try:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            pass
        self._capture = capture

    def read(self) -> np.ndarray:
        if not self.is_open:
            raise CameraError("A câmera não está aberta.")
        assert self._capture is not None
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise CameraError("Falha ao ler um quadro da webcam.")
        return frame

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> Camera:
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
