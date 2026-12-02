"""Shared, framework-independent data types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GazeSample:
    """One tracking observation.

    ``t`` is monotonic time in seconds.  ``x``/``y`` are normalized screen
    coordinates in the closed interval [0, 1].  ``quality`` is the final
    confidence score combining image quality, calibration novelty and the
    calibration validation error.  ``raw_quality`` is the image-only quality.
    """

    t: float
    face_visible: bool
    quality: float = 0.0
    x: float | None = None
    y: float | None = None
    features: tuple[float, ...] | None = None
    raw_quality: float | None = None
    head_pose: tuple[float, float, float] | None = None
    face_bbox: tuple[int, int, int, int] | None = None
    synthetic: bool = False

    raw_x: float | None = None
    raw_y: float | None = None
    processed_at: float | None = None
    invalid_reason: str | None = None

    @property
    def has_gaze(self) -> bool:
        return self.face_visible and self.x is not None and self.y is not None


@dataclass
class GazePoint:
    """Gaze sample stored inside one experimental trial."""

    t_offset: float
    quality: float
    x: float | None = None
    y: float | None = None
    region: str = "unavailable"
    raw_x: float | None = None
    raw_y: float | None = None
    processing_latency_s: float | None = None
    delivery_latency_s: float | None = None
    head_pose: tuple[float, float, float] | None = None
    invalid_reason: str | None = None


def quality_label(quality: float) -> str:
    """Human-readable label used consistently in the UI and reports."""

    if quality >= 0.65:
        return "boa"
    if quality >= 0.40:
        return "moderada"
    if quality > 0.0:
        return "baixa"
    return "sem dados"
