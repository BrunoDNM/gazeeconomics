"""Explicitly synthetic data used by the demonstration mode."""

from __future__ import annotations

import random

from .calibration import CalibrationResult, CalibrationSample, train_calibration
from .eye_tracker import FEATURE_NAMES

DEMO_POINT_TARGETS = [
    (0.10, 0.10),
    (0.50, 0.10),
    (0.90, 0.10),
    (0.10, 0.50),
    (0.50, 0.50),
    (0.90, 0.50),
    (0.10, 0.90),
    (0.50, 0.90),
    (0.90, 0.90),
]
DEMO_VALIDATION_TARGETS = [
    (0.25, 0.25),
    (0.75, 0.25),
    (0.25, 0.75),
    (0.75, 0.75),
]


def synthetic_features_for_target(
    x: float, y: float, rng: random.Random, noise: float = 0.022
) -> tuple[float, ...]:
    """Generate plausible eye features causally related to a screen target.

    This is *not* a model of a real person; it exists solely so the full UI,
    storage and metric pipeline can be exercised without a webcam.
    """

    def jitter(scale: float = noise) -> float:
        return rng.gauss(0.0, scale)

    left_h = 0.16 + 0.68 * x + jitter()
    right_h = 0.16 + 0.68 * x + jitter()
    left_v = 0.20 + 0.58 * y + jitter()
    right_v = 0.20 + 0.58 * y + jitter()
    left_open = 0.29 + jitter(0.018)
    right_open = 0.29 + jitter(0.018)
    yaw = (x - 0.5) * 0.14 + jitter(0.006)
    pitch = (y - 0.5) * 0.10 + jitter(0.006)
    roll = jitter(0.008)
    nose_x = (x - 0.5) * 0.08 + jitter(0.008)
    nose_y = 0.50 + (y - 0.5) * 0.05 + jitter(0.008)
    face_x = (x - 0.5) * 0.15 + jitter(0.012)
    face_y = (y - 0.5) * 0.10 + jitter(0.012)
    values = (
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
        yaw,
        pitch,
        roll,
        nose_x,
        nose_y,
        face_x,
        face_y,
    )
    assert len(values) == len(FEATURE_NAMES)
    return tuple(float(value) for value in values)


def synthetic_features_observation(
    x: float, y: float, rng: random.Random
) -> tuple[tuple[float, ...], float]:
    quality = max(0.55, min(0.98, 0.86 + rng.gauss(0.0, 0.035)))
    return synthetic_features_for_target(x, y, rng), quality


def build_demo_calibration(
    screen_width: int,
    screen_height: int,
    *,
    seed: int = 2026,
    samples_per_point: int = 22,
    validation_samples_per_point: int = 14,
    alpha: float = 1.0,
) -> CalibrationResult:
    rng = random.Random(seed)
    training: list[CalibrationSample] = []
    validation: list[CalibrationSample] = []
    timestamp = 0.0
    for point_index, (target_x, target_y) in enumerate(DEMO_POINT_TARGETS):
        for _ in range(samples_per_point):
            timestamp += 1.0 / 30.0
            features, quality = synthetic_features_observation(target_x, target_y, rng)
            training.append(
                CalibrationSample(
                    features=features,
                    target_x=target_x,
                    target_y=target_y,
                    quality=quality,
                    point_index=point_index,
                    timestamp=timestamp,
                    split="train",
                )
            )
    for offset, (target_x, target_y) in enumerate(DEMO_VALIDATION_TARGETS):
        for _ in range(validation_samples_per_point):
            timestamp += 1.0 / 30.0
            features, quality = synthetic_features_observation(target_x, target_y, rng)
            validation.append(
                CalibrationSample(
                    features=features,
                    target_x=target_x,
                    target_y=target_y,
                    quality=quality,
                    point_index=len(DEMO_POINT_TARGETS) + offset,
                    timestamp=timestamp,
                    split="validation",
                )
            )
    return train_calibration(
        training,
        validation,
        alpha=alpha,
        screen_width=screen_width,
        screen_height=screen_height,
    )
