"""Webcam eye/face geometry using MediaPipe Face Landmarker.

The module extracts *relative* eye features and head pose.  It deliberately
never treats iris pixel position as a screen coordinate; screen mapping is
learned by the calibration model.
"""

from __future__ import annotations

import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .paths import face_model_path

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MIN_MODEL_BYTES = 1_000_000

# MediaPipe Face Mesh / Face Landmarker indices.
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
LEFT_IRIS_CENTER = 468
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
RIGHT_IRIS_CENTER = 473
NOSE_TIP = 1
CHIN = 152
LEFT_MOUTH = 61
RIGHT_MOUTH = 291

FEATURE_NAMES: tuple[str, ...] = (
    "left_iris_h",
    "left_iris_v",
    "right_iris_h",
    "right_iris_v",
    "iris_h_mean",
    "iris_v_mean",
    "iris_h_convergence",
    "iris_v_convergence",
    "left_eye_open",
    "right_eye_open",
    "head_yaw",
    "head_pitch",
    "head_roll",
    "nose_offset_x",
    "nose_offset_y",
    "face_offset_x",
    "face_offset_y",
)

# Approximate generic 3-D face geometry in millimetres, with image y pointing
# down. This is a head-pose proxy, not a measured face or calibrated camera.
_CANONICAL_FACE = np.array(
    [
        (0.0, 0.0, 0.0),  # nose tip
        (0.0, 63.6, -12.7),  # chin; image convention: y points down
        (-43.3, -32.7, -26.0),  # image-left eye outer
        (43.3, -32.7, -26.0),  # image-right eye outer
        (-28.9, 28.9, -24.1),  # image-left mouth corner
        (28.9, 28.9, -24.1),  # image-right mouth corner
    ],
    dtype=np.float64,
)
_POSE_INDICES = (NOSE_TIP, CHIN, LEFT_EYE_OUTER, RIGHT_EYE_OUTER, LEFT_MOUTH, RIGHT_MOUTH)


class TrackingBackendError(RuntimeError):
    pass


class FeatureExtractionError(ValueError):
    pass


@dataclass
class FaceObservation:
    features: tuple[float, ...]
    raw_quality: float
    head_pose: tuple[float, float, float] | None
    face_bbox: tuple[int, int, int, int] | None
    landmarks: np.ndarray | None = None


class FaceDetector(Protocol):
    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        """Return a (N, 3) array of normalized landmarks, or None."""

    def close(self) -> None: ...


def ensure_face_model(
    path: Path | None = None,
    allow_download: bool = True,
    timeout: float = 60.0,
) -> Path:
    """Return the local Face Landmarker model, downloading it once if needed.

    Only the model file is downloaded; webcam images never leave the machine.
    """

    target = Path(path) if path is not None else face_model_path()
    if target.is_file() and target.stat().st_size >= MIN_MODEL_BYTES:
        return target
    if not allow_download:
        raise TrackingBackendError(
            "Modelo do MediaPipe não encontrado. Baixe manualmente de "
            f"{FACE_MODEL_URL} e salve em {target}."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(FACE_MODEL_URL, headers={"User-Agent": "GazeEconomics/0.1"})
    try:
        with (
            urllib.request.urlopen(request, timeout=timeout) as response,
            partial.open("wb") as handle,
        ):
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
        if partial.stat().st_size < MIN_MODEL_BYTES:
            raise TrackingBackendError("O download do modelo retornou um arquivo inválido.")
        partial.replace(target)
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        partial.unlink(missing_ok=True)
        raise TrackingBackendError(
            "Não foi possível baixar o modelo do MediaPipe. Verifique a conexão "
            f"ou baixe manualmente de {FACE_MODEL_URL} para {target}."
        ) from exc
    return target


class MediaPipeFaceLandmarker:
    """Current MediaPipe Tasks API (Face Landmarker, VIDEO mode)."""

    def __init__(
        self,
        model_path: Path | None = None,
        allow_download: bool = True,
        min_detection_confidence: float = 0.5,
    ) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:  # pragma: no cover - depends on installation
            raise TrackingBackendError(
                "MediaPipe não está instalado. Execute: pip install -r requirements.txt"
            ) from exc

        self._mp = mp
        model = ensure_face_model(model_path, allow_download=allow_download)
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        if frame_bgr is None or frame_bgr.size == 0:
            raise TrackingBackendError("Quadro de câmera vazio.")
        # FaceLandmarker requires strictly increasing video timestamps.
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        try:
            result = self._landmarker.detect_for_video(image, timestamp_ms)
        except Exception as exc:  # MediaPipe raises various runtime errors
            raise TrackingBackendError(f"Falha no MediaPipe: {exc}") from exc
        if not result.face_landmarks:
            return None
        face = result.face_landmarks[0]
        return np.array([(lm.x, lm.y, lm.z) for lm in face], dtype=np.float64)

    def close(self) -> None:
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            landmarker.close()
            self._landmarker = None


def _projected_eye_geometry(
    landmarks: np.ndarray,
    outer_idx: int,
    inner_idx: int,
    top_idx: int,
    bottom_idx: int,
    iris_idx: int,
    width: int,
    height: int,
) -> tuple[float, float, float, bool]:
    pixels = landmarks[:, :2] * np.array([width, height], dtype=np.float64)
    outer = pixels[outer_idx]
    inner = pixels[inner_idx]
    top = pixels[top_idx]
    bottom = pixels[bottom_idx]
    iris = pixels[iris_idx]

    horizontal_axis = inner - outer
    vertical_axis = bottom - top
    eye_width = float(np.linalg.norm(horizontal_axis))
    eye_height = float(np.linalg.norm(vertical_axis))
    if not np.isfinite(eye_width) or eye_width < 1e-6:
        return 0.5, 0.5, 0.0, False

    horizontal = float(np.dot(iris - outer, horizontal_axis) / (eye_width**2))
    vertical = (
        float(np.dot(iris - top, vertical_axis) / (eye_height**2)) if eye_height > 1e-6 else 0.5
    )
    openness = eye_height / eye_width
    valid = all(math.isfinite(v) for v in (horizontal, vertical, openness))
    # Clipping removes pathological landmarks while keeping local variation.
    horizontal = float(np.clip(horizontal, -0.4, 1.4))
    vertical = float(np.clip(vertical, -0.4, 1.4))
    return horizontal, vertical, float(np.clip(openness, 0.0, 1.5)), valid


def _head_pose(landmarks: np.ndarray, width: int, height: int) -> tuple[float, float, float] | None:
    image_points = np.array(
        [(landmarks[idx, 0] * width, landmarks[idx, 1] * height) for idx in _POSE_INDICES],
        dtype=np.float64,
    )
    focal = float(width) * 0.9
    camera_matrix = np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    try:
        success, rvec, _tvec = cv2.solvePnP(
            _CANONICAL_FACE,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        return None
    if not success:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    yaw = math.degrees(math.atan2(-rotation[2, 0], sy))
    pitch = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
    roll = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    angles = (yaw, pitch, roll)
    if not all(math.isfinite(v) and abs(v) < 120 for v in angles):
        return None
    return angles


def extract_features(landmarks: np.ndarray, image_width: int, image_height: int) -> FaceObservation:
    """Convert 478 face landmarks into a calibration feature vector."""

    if (
        landmarks is None
        or landmarks.ndim != 2
        or landmarks.shape[1] < 3
        or len(landmarks) <= RIGHT_IRIS_CENTER
        or not np.all(np.isfinite(landmarks))
    ):
        raise FeatureExtractionError("Landmarks faciais insuficientes.")
    if image_width <= 0 or image_height <= 0:
        raise FeatureExtractionError("Dimensões de imagem inválidas.")

    left_h, left_v, left_open, left_valid = _projected_eye_geometry(
        landmarks,
        LEFT_EYE_OUTER,
        LEFT_EYE_INNER,
        LEFT_EYE_TOP,
        LEFT_EYE_BOTTOM,
        LEFT_IRIS_CENTER,
        image_width,
        image_height,
    )
    right_h, right_v, right_open, right_valid = _projected_eye_geometry(
        landmarks,
        RIGHT_EYE_OUTER,
        RIGHT_EYE_INNER,
        RIGHT_EYE_TOP,
        RIGHT_EYE_BOTTOM,
        RIGHT_IRIS_CENTER,
        image_width,
        image_height,
    )

    pixels = landmarks[:, :2] * np.array([image_width, image_height], dtype=np.float64)
    eye_mid = (
        pixels[LEFT_EYE_OUTER]
        + pixels[LEFT_EYE_INNER]
        + pixels[RIGHT_EYE_OUTER]
        + pixels[RIGHT_EYE_INNER]
    ) / 4.0
    interocular = float(np.linalg.norm(pixels[RIGHT_EYE_OUTER] - pixels[LEFT_EYE_OUTER]))
    if not np.isfinite(interocular) or interocular < 1.0:
        interocular = max(1.0, float(image_width) * 0.08)
    nose_offset = (pixels[NOSE_TIP] - eye_mid) / interocular

    bbox_min = np.min(pixels, axis=0)
    bbox_max = np.max(pixels, axis=0)
    bbox_center = (bbox_min + bbox_max) / 2.0
    face_offset_x = (bbox_center[0] / image_width - 0.5) * 2.0
    face_offset_y = (bbox_center[1] / image_height - 0.5) * 2.0

    pose = _head_pose(landmarks, image_width, image_height)
    if pose is None:
        yaw_f, pitch_f, roll_f = 0.0, 0.0, 0.0
    else:
        yaw_f, pitch_f, roll_f = (pose[0] / 45.0, pose[1] / 45.0, pose[2] / 45.0)

    features = (
        left_h,
        left_v,
        right_h,
        right_v,
        (left_h + right_h) / 2.0,
        (left_v + right_v) / 2.0,
        left_h - right_h,
        left_v - right_v,
        left_open,
        right_open,
        yaw_f,
        pitch_f,
        roll_f,
        float(nose_offset[0]),
        float(nose_offset[1]),
        float(face_offset_x),
        float(face_offset_y),
    )
    if not all(math.isfinite(value) for value in features):
        raise FeatureExtractionError("Features não finitas.")

    quality = 1.0
    if not (left_valid and right_valid):
        quality *= 0.25
    min_open = min(left_open, right_open)
    if min_open < 0.12:
        quality *= float(np.clip(min_open / 0.12, 0.05, 1.0))
    if min_open > 0.9:
        quality *= 0.9
    for horizontal, vertical in ((left_h, left_v), (right_h, right_v)):
        horizontal_excess = max(0.0, -horizontal, horizontal - 1.0)
        vertical_excess = max(0.0, -vertical, vertical - 1.0)
        excess = horizontal_excess + vertical_excess
        if excess > 0:
            quality *= float(np.clip(1.0 - excess * 2.5, 0.35, 1.0))
    interocular_ratio = interocular / image_width
    if interocular_ratio < 0.035:
        quality *= float(np.clip(interocular_ratio / 0.035, 0.3, 1.0))
    elif interocular_ratio > 0.40:
        quality *= 0.85
    if pose is None:
        quality *= 0.05  # Missing pose must not masquerade as a neutral head.
    else:
        yaw, pitch, roll = pose
        if abs(yaw) > 25:
            quality *= float(np.clip(1.0 - (abs(yaw) - 25) / 40, 0.3, 1.0))
        if abs(pitch) > 25:
            quality *= float(np.clip(1.0 - (abs(pitch) - 25) / 40, 0.3, 1.0))
        if abs(roll) > 30:
            quality *= float(np.clip(1.0 - (abs(roll) - 30) / 45, 0.35, 1.0))
    margin_x = image_width * 0.015
    margin_y = image_height * 0.015
    if (
        bbox_min[0] < margin_x
        or bbox_min[1] < margin_y
        or bbox_max[0] > image_width - margin_x
        or bbox_max[1] > image_height - margin_y
    ):
        quality *= 0.85

    bbox = (
        int(np.clip(bbox_min[0], 0, image_width)),
        int(np.clip(bbox_min[1], 0, image_height)),
        int(np.clip(bbox_max[0], 0, image_width)),
        int(np.clip(bbox_max[1], 0, image_height)),
    )
    return FaceObservation(
        features=features,
        raw_quality=float(np.clip(quality, 0.0, 1.0)),
        head_pose=pose,
        face_bbox=bbox,
        landmarks=landmarks,
    )


class EyeTracker:
    """Owns the face detector and converts frames into face observations."""

    def __init__(
        self,
        detector: FaceDetector | None = None,
        model_path: Path | None = None,
        allow_download: bool = True,
    ) -> None:
        self.detector = detector or MediaPipeFaceLandmarker(
            model_path=model_path, allow_download=allow_download
        )

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceObservation | None:
        landmarks = self.detector.detect(frame_bgr, timestamp_ms)
        if landmarks is None:
            return None
        height, width = frame_bgr.shape[:2]
        return extract_features(landmarks, width, height)

    def close(self) -> None:
        try:
            self.detector.close()
        except Exception:
            pass


def monotonic_timestamp_ms(start: float = 0.0) -> int:
    return int((time.monotonic() - start) * 1000)
