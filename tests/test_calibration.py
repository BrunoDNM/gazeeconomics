import random
from dataclasses import replace

import pytest

from src.calibration import GazeCalibrationModel, GazeSmoother, train_calibration
from src.demo import synthetic_features_for_target


def test_ridge_generalizes_to_separate_synthetic_points(calibration):
    train_targets = {(s.target_x, s.target_y) for s in calibration.train_samples}
    validation_targets = {(s.target_x, s.target_y) for s in calibration.validation_samples}
    assert len(train_targets) == 9
    assert len(validation_targets) == 4
    assert train_targets.isdisjoint(validation_targets)
    assert calibration.metrics.kind == "independent"
    assert calibration.metrics.median_px < 60  # Synthetic fixture only.
    assert all(s.predicted_x is not None for s in calibration.validation_samples)
    x, y, quality = calibration.model.predict(
        synthetic_features_for_target(0.3, 0.7, random.Random(4))
    )
    assert x == pytest.approx(0.3, abs=0.06)
    assert y == pytest.approx(0.7, abs=0.06)
    assert 0 < quality <= 1


def test_model_roundtrip_without_pickle(calibration):
    restored = GazeCalibrationModel.from_json(calibration.model.to_json())
    features = calibration.train_samples[0].features
    assert restored.predict(features) == calibration.model.predict(features)


def test_insufficient_or_low_quality_training_rejected(calibration):
    with pytest.raises(ValueError, match="insuficientes"):
        train_calibration(calibration.train_samples[:4])
    with pytest.raises(ValueError, match="insuficientes"):
        train_calibration([replace(s, quality=0.1) for s in calibration.train_samples])


def test_fallback_validation_is_explicit(calibration):
    result = train_calibration(calibration.train_samples)
    assert result.metrics.kind == "cross_validation"
    assert result.validation_count == 0


@pytest.mark.parametrize("features", [(float("nan"),) * 17, (float("inf"),) * 17, (0.0,) * 3])
def test_invalid_prediction_rejected(calibration, features):
    with pytest.raises(ValueError):
        calibration.model.predict(features)


def test_smoother_resets_after_loss_and_long_gap():
    smoother = GazeSmoother()
    assert smoother.update(0.2, 0.2, 1) == (0.2, 0.2)
    x, y = smoother.update(0.8, 0.8, 1.03)
    assert 0.2 < x < 0.8 and 0.2 < y < 0.8
    assert smoother.update(0.9, 0.9, 2) == (0.9, 0.9)
    smoother.reset()
    assert smoother.update(0.1, 0.1, 2.03) == (0.1, 0.1)
