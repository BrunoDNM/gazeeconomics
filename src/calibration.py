"""Calibration data, Ridge gaze regression, validation and smoothing."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from .eye_tracker import FEATURE_NAMES
from .models import quality_label

MIN_SAMPLE_QUALITY = 0.25
MIN_TRAINING_SAMPLES = 18
MIN_TRAINING_POINTS = 5
MIN_INDEPENDENT_VALIDATION_SAMPLES = 4
DEFAULT_RIDGE_ALPHA = 1.0


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class CalibrationSample:
    features: tuple[float, ...]
    target_x: float
    target_y: float
    quality: float
    point_index: int
    timestamp: float = 0.0
    split: str = "train"
    predicted_x: float | None = None
    predicted_y: float | None = None


@dataclass
class CalibrationMetrics:
    n: int
    mae: float
    rmse: float
    median: float
    p90: float
    max_error: float
    mae_x: float
    mae_y: float
    mae_px: float
    median_px: float
    p90_px: float
    diag_fraction: float
    label: str
    kind: str = "independent"

    def as_dict(self) -> dict:
        return {
            "n": int(self.n),
            "mae": float(self.mae),
            "rmse": float(self.rmse),
            "median": float(self.median),
            "p90": float(self.p90),
            "max_error": float(self.max_error),
            "mae_x": float(self.mae_x),
            "mae_y": float(self.mae_y),
            "mae_px": float(self.mae_px),
            "median_px": float(self.median_px),
            "p90_px": float(self.p90_px),
            "diag_fraction": float(self.diag_fraction),
            "label": self.label,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: dict) -> CalibrationMetrics:
        return cls(
            n=int(data["n"]),
            mae=float(data["mae"]),
            rmse=float(data["rmse"]),
            median=float(data["median"]),
            p90=float(data["p90"]),
            max_error=float(data["max_error"]),
            mae_x=float(data["mae_x"]),
            mae_y=float(data["mae_y"]),
            mae_px=float(data["mae_px"]),
            median_px=float(data["median_px"]),
            p90_px=float(data["p90_px"]),
            diag_fraction=float(data["diag_fraction"]),
            label=str(data["label"]),
            kind=str(data.get("kind", "independent")),
        )


@dataclass
class GazeCalibrationModel:
    feature_names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    coef_x: np.ndarray
    coef_y: np.ndarray
    intercept_x: float
    intercept_y: float
    alpha: float
    screen_width: int
    screen_height: int
    trained_at: str
    train_mae: float
    metrics: CalibrationMetrics | None = None
    train_samples: int = 0

    def predict_raw(self, features: Sequence[float]) -> tuple[float, float]:
        """Unclipped prediction for spatial error measurement and auditing."""
        vector = np.asarray(features, dtype=np.float64)
        if vector.shape != (len(self.feature_names),) or not np.all(np.isfinite(vector)):
            raise ValueError("Características inválidas.")
        standardized = (vector - self.mean) / self.scale
        return self._predict_standardized(standardized)

    def _predict_standardized(self, standardized: np.ndarray) -> tuple[float, float]:
        result = (
            float(standardized @ self.coef_x + self.intercept_x),
            float(standardized @ self.coef_y + self.intercept_y),
        )
        if not all(math.isfinite(v) for v in result):
            raise ValueError("Predição não finita.")
        return result

    def predict(
        self, features: Sequence[float], base_quality: float = 1.0
    ) -> tuple[float, float, float]:
        vector = np.asarray(features, dtype=np.float64)
        if vector.shape != (len(self.feature_names),):
            raise ValueError(
                f"Esperadas {len(self.feature_names)} features, recebidas {vector.size}."
            )
        if not np.all(np.isfinite(vector)) or not math.isfinite(base_quality):
            raise ValueError("Características e qualidade devem ser finitas.")
        standardized = (vector - self.mean) / self.scale
        x, y = self._predict_standardized(standardized)
        outside = not (0 <= x <= 1 and 0 <= y <= 1)
        x = float(np.clip(x, 0.0, 1.0))
        y = float(np.clip(y, 0.0, 1.0))

        # Confidence: image quality x distance from the calibration feature
        # distribution x validation accuracy.  This is a heuristic indicator,
        # not a probabilistic guarantee.
        novelty = float(np.mean(np.abs(standardized)))
        novelty_factor = float(np.clip(1.15 - 0.18 * novelty, 0.25, 1.0))
        validation_error = self.metrics.diag_fraction if self.metrics else 0.06
        validation_factor = float(
            np.clip(1.0 - 5.0 * max(0.0, validation_error - 0.025), 0.25, 1.0)
        )
        confidence = float(
            np.clip(max(0.0, base_quality) * novelty_factor * validation_factor, 0.0, 1.0)
        )
        return x, y, 0.0 if outside or np.any(np.abs(standardized[10:]) > 6.0) else confidence

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "feature_names": list(self.feature_names),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef_x": self.coef_x.tolist(),
            "coef_y": self.coef_y.tolist(),
            "intercept_x": float(self.intercept_x),
            "intercept_y": float(self.intercept_y),
            "alpha": float(self.alpha),
            "screen_width": int(self.screen_width),
            "screen_height": int(self.screen_height),
            "trained_at": self.trained_at,
            "train_mae": float(self.train_mae),
            "train_samples": int(self.train_samples),
            "metrics": self.metrics.as_dict() if self.metrics else None,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict) -> GazeCalibrationModel:
        if int(data.get("version", 1)) != 1:
            raise ValueError("Versão de modelo de calibração não suportada.")
        metrics_data = data.get("metrics")
        n = len(FEATURE_NAMES)
        if tuple(data["feature_names"]) != FEATURE_NAMES:
            raise ValueError("Esquema de características incompatível.")
        for key in ("mean", "scale", "coef_x", "coef_y"):
            array = np.asarray(data[key], dtype=float)
            if array.shape != (n,) or not np.isfinite(array).all():
                raise ValueError("Coeficientes inválidos.")
        if np.any(np.asarray(data["scale"]) <= 0):
            raise ValueError("Escalas devem ser positivas.")
        for key in ("intercept_x", "intercept_y", "alpha", "train_mae"):
            if not math.isfinite(float(data[key])):
                raise ValueError("Modelo não finito.")
        if min(data["screen_width"], data["screen_height"], data["alpha"]) <= 0:
            raise ValueError("Dimensões/regularização inválidas.")
        return cls(
            feature_names=tuple(data["feature_names"]),
            mean=np.asarray(data["mean"], dtype=np.float64),
            scale=np.asarray(data["scale"], dtype=np.float64),
            coef_x=np.asarray(data["coef_x"], dtype=np.float64),
            coef_y=np.asarray(data["coef_y"], dtype=np.float64),
            intercept_x=float(data["intercept_x"]),
            intercept_y=float(data["intercept_y"]),
            alpha=float(data["alpha"]),
            screen_width=int(data["screen_width"]),
            screen_height=int(data["screen_height"]),
            trained_at=str(data["trained_at"]),
            train_mae=float(data["train_mae"]),
            train_samples=int(data.get("train_samples", 0)),
            metrics=CalibrationMetrics.from_dict(metrics_data) if metrics_data else None,
        )

    @classmethod
    def from_json(cls, text: str) -> GazeCalibrationModel:
        return cls.from_dict(json.loads(text))


@dataclass
class CalibrationResult:
    model: GazeCalibrationModel
    metrics: CalibrationMetrics
    train_samples: list[CalibrationSample] = field(default_factory=list)
    validation_samples: list[CalibrationSample] = field(default_factory=list)
    train_count: int = 0
    validation_count: int = 0


def _valid_sample(sample: CalibrationSample) -> bool:
    return (
        math.isfinite(sample.quality)
        and MIN_SAMPLE_QUALITY <= sample.quality <= 1
        and len(sample.features) == len(FEATURE_NAMES)
        and all(math.isfinite(value) for value in sample.features)
        and math.isfinite(sample.target_x)
        and math.isfinite(sample.target_y)
        and math.isfinite(sample.timestamp)
        and 0 <= sample.target_x <= 1
        and 0 <= sample.target_y <= 1
    )


def _fit_ridge(
    samples: list[CalibrationSample], alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    x = np.asarray([sample.features for sample in samples], dtype=np.float64)
    y = np.asarray([[sample.target_x, sample.target_y] for sample in samples], dtype=np.float64)
    weights = np.asarray(
        [max(0.25, min(1.0, sample.quality)) for sample in samples], dtype=np.float64
    )
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    x_scaled = (x - mean) / scale
    model_x = Ridge(alpha=alpha).fit(x_scaled, y[:, 0], sample_weight=weights)
    model_y = Ridge(alpha=alpha).fit(x_scaled, y[:, 1], sample_weight=weights)
    return (
        mean,
        scale,
        np.asarray(model_x.coef_, dtype=np.float64),
        np.asarray(model_y.coef_, dtype=np.float64),
        float(model_x.intercept_),
        float(model_y.intercept_),
    )


def _predict_from_parts(
    mean: np.ndarray,
    scale: np.ndarray,
    coef_x: np.ndarray,
    coef_y: np.ndarray,
    intercept_x: float,
    intercept_y: float,
    features: Sequence[float],
) -> tuple[float, float]:
    vector = (np.asarray(features, dtype=np.float64) - mean) / scale
    return (
        float(np.dot(vector, coef_x) + intercept_x),
        float(np.dot(vector, coef_y) + intercept_y),
    )


def compute_metrics(
    predictions: Sequence[tuple[float, float]],
    samples: Sequence[CalibrationSample],
    screen_width: int,
    screen_height: int,
    kind: str,
) -> CalibrationMetrics:
    if not samples or len(predictions) != len(samples):
        raise ValueError("Amostras e predições devem ter mesmo tamanho não nulo.")
    if screen_width <= 0 or screen_height <= 0 or not np.isfinite(predictions).all():
        raise ValueError("Dimensões/predições inválidas.")
    errors_x = np.asarray(
        [pred[0] - sample.target_x for pred, sample in zip(predictions, samples)],
        dtype=np.float64,
    )
    errors_y = np.asarray(
        [pred[1] - sample.target_y for pred, sample in zip(predictions, samples)],
        dtype=np.float64,
    )
    errors = np.hypot(errors_x, errors_y)
    px_errors = np.hypot(errors_x * screen_width, errors_y * screen_height)
    diagonal = math.hypot(max(1, screen_width), max(1, screen_height))
    median_px = float(np.median(px_errors))
    diag_fraction = median_px / diagonal
    if diag_fraction <= 0.035:
        label = "boa"
    elif diag_fraction <= 0.075:
        label = "moderada"
    else:
        label = "limitada"
    return CalibrationMetrics(
        n=len(samples),
        mae=float(np.mean(errors)),
        rmse=float(np.sqrt(np.mean(errors**2))),
        median=float(np.median(errors)),
        p90=float(np.percentile(errors, 90)),
        max_error=float(np.max(errors)),
        mae_x=float(np.mean(np.abs(errors_x))),
        mae_y=float(np.mean(np.abs(errors_y))),
        mae_px=float(np.mean(px_errors)),
        median_px=median_px,
        p90_px=float(np.percentile(px_errors, 90)),
        diag_fraction=float(diag_fraction),
        label=label,
        kind=kind,
    )


def evaluate_model(
    model: GazeCalibrationModel, samples: Sequence[CalibrationSample]
) -> tuple[list[CalibrationSample], CalibrationMetrics]:
    valid = [replace(sample) for sample in samples if _valid_sample(sample)]
    if not valid:
        raise ValueError("Nenhuma amostra de validação com boa qualidade.")
    predictions = []
    for sample in valid:
        x, y = model.predict_raw(sample.features)
        sample.predicted_x = x
        sample.predicted_y = y
        predictions.append((x, y))
    metrics = compute_metrics(
        predictions, valid, model.screen_width, model.screen_height, kind="independent"
    )
    return valid, metrics


def target_groups(samples: Sequence[CalibrationSample]) -> np.ndarray:
    """Stable group IDs for equal screen targets, in lexicographic target order."""
    targets = [(sample.target_x, sample.target_y) for sample in samples]
    identifiers = {target: i for i, target in enumerate(sorted(set(targets)))}
    return np.fromiter((identifiers[target] for target in targets), dtype=int, count=len(targets))


def _cross_validate(
    samples: list[CalibrationSample],
    alpha: float,
    screen_width: int,
    screen_height: int,
) -> CalibrationMetrics:
    groups = target_groups(samples)
    unique_groups = np.unique(groups)
    n_splits = min(5, len(unique_groups))
    if n_splits < 2:
        raise ValueError("Pontos de calibração insuficientes para validação cruzada.")
    predictions: list[tuple[float, float] | None] = [None] * len(samples)
    splitter = GroupKFold(n_splits=n_splits)
    for train_idx, test_idx in splitter.split(np.zeros(len(samples)), groups=groups):
        train = [samples[i] for i in train_idx]
        test = [samples[i] for i in test_idx]
        if len(train) < 2 or not test:
            continue
        mean, scale, cx, cy, ix, iy = _fit_ridge(train, alpha)
        for index in test_idx:
            predictions[index] = _predict_from_parts(
                mean, scale, cx, cy, ix, iy, samples[index].features
            )
    paired_samples = []
    paired_predictions = []
    for sample, prediction in zip(samples, predictions):
        if prediction is not None:
            paired_samples.append(sample)
            paired_predictions.append(prediction)
    if not paired_samples:
        raise ValueError("Não foi possível calcular validação cruzada.")
    return compute_metrics(
        paired_predictions, paired_samples, screen_width, screen_height, kind="cross_validation"
    )


def train_calibration(
    training_samples: Iterable[CalibrationSample],
    validation_samples: Iterable[CalibrationSample] = (),
    *,
    alpha: float = DEFAULT_RIDGE_ALPHA,
    screen_width: int = 1920,
    screen_height: int = 1080,
) -> CalibrationResult:
    """Fit a Ridge model on 9-point data and validate on held-out points.

    If fewer than four independent validation samples are available, a
    grouped cross-validation by calibration point is used and the report is
    explicitly marked ``cross_validation`` instead of pretending it is an
    independent validation.
    """

    if screen_width <= 0 or screen_height <= 0 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Tela e regularização devem ser positivas.")
    train_all = [replace(sample) for sample in training_samples]
    valid_train = [sample for sample in train_all if _valid_sample(sample)]
    valid_validation = [replace(s) for s in validation_samples if _valid_sample(s)]
    assert_disjoint(valid_train, valid_validation)
    points = {(sample.target_x, sample.target_y) for sample in valid_train}
    if len(valid_train) < MIN_TRAINING_SAMPLES or len(points) < MIN_TRAINING_POINTS:
        raise ValueError(
            "Amostras de calibração insuficientes. Olhe para todos os pontos, "
            "mantenha o rosto visível e tente novamente."
        )

    mean, scale, coef_x, coef_y, intercept_x, intercept_y = _fit_ridge(valid_train, alpha)
    train_predictions = [
        _predict_from_parts(mean, scale, coef_x, coef_y, intercept_x, intercept_y, sample.features)
        for sample in valid_train
    ]
    train_metrics = compute_metrics(
        train_predictions, valid_train, screen_width, screen_height, kind="training"
    )

    valid_validation = [replace(sample) for sample in validation_samples if _valid_sample(sample)]
    validation_kind = "independent"
    if (
        len(valid_validation) >= MIN_INDEPENDENT_VALIDATION_SAMPLES
        and len({(s.target_x, s.target_y) for s in valid_validation}) >= 4
    ):
        temporary = GazeCalibrationModel(
            feature_names=FEATURE_NAMES,
            mean=mean,
            scale=scale,
            coef_x=coef_x,
            coef_y=coef_y,
            intercept_x=intercept_x,
            intercept_y=intercept_y,
            alpha=alpha,
            screen_width=screen_width,
            screen_height=screen_height,
            trained_at=utc_now_iso(),
            train_mae=train_metrics.mae,
            train_samples=len(valid_train),
        )
        valid_validation, metrics = evaluate_model(temporary, valid_validation)
    else:
        metrics = _cross_validate(valid_train, alpha, screen_width, screen_height)
        metrics = replace(metrics, kind="cross_validation", label=metrics.label)
        validation_kind = "cross_validation"
        valid_validation = []

    model = GazeCalibrationModel(
        feature_names=FEATURE_NAMES,
        mean=mean,
        scale=scale,
        coef_x=coef_x,
        coef_y=coef_y,
        intercept_x=intercept_x,
        intercept_y=intercept_y,
        alpha=alpha,
        screen_width=screen_width,
        screen_height=screen_height,
        trained_at=utc_now_iso(),
        train_mae=train_metrics.mae,
        metrics=metrics,
        train_samples=len(valid_train),
    )
    return CalibrationResult(
        model=model,
        metrics=metrics,
        train_samples=valid_train,
        validation_samples=valid_validation,
        train_count=len(valid_train),
        validation_count=len(valid_validation) if validation_kind == "independent" else 0,
    )


def assert_disjoint(train: Sequence[CalibrationSample], test: Sequence[CalibrationSample]) -> None:
    """Reject repeated targets or feature rows even if IDs/split labels differ."""
    for a in train:
        for b in test:
            if np.allclose((a.target_x, a.target_y), (b.target_x, b.target_y), atol=1e-6, rtol=0):
                raise ValueError("Vazamento: alvo compartilhado entre treino e validação.")
    if {s.features for s in train} & {s.features for s in test}:
        raise ValueError("Vazamento: características duplicadas entre treino e validação.")


class _LowPassFilter:
    def __init__(self) -> None:
        self._value: float | None = None

    def filter(self, value: float, alpha: float) -> float:
        if self._value is None:
            self._value = value
        else:
            self._value = alpha * value + (1.0 - alpha) * self._value
        return self._value

    def reset(self) -> None:
        self._value = None


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(1e-6, cutoff))
    return 1.0 / (1.0 + tau / max(1e-6, dt))


class OneEuroFilter:
    """Adaptive smoothing: stable at fixation, responsive during saccades."""

    def __init__(self, min_cutoff: float = 0.8, beta: float = 1.2, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = _LowPassFilter()
        self._dx = _LowPassFilter()
        self._last_value: float | None = None
        self._last_time: float | None = None

    def filter(self, value: float, timestamp: float) -> float:
        if (
            self._last_time is None
            or self._last_value is None
            or (timestamp <= self._last_time or timestamp - self._last_time > 0.35)
        ):
            self.reset()
            self._last_value = value
            self._last_time = timestamp
            self._x.filter(value, 1.0)
            self._dx.filter(0.0, 1.0)
            return value
        dt = max(1e-3, min(0.2, timestamp - self._last_time))
        derivative = (value - self._last_value) / dt
        smoothed_derivative = self._dx.filter(derivative, _alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(smoothed_derivative)
        smoothed = self._x.filter(value, _alpha(cutoff, dt))
        self._last_value = value
        self._last_time = timestamp
        return smoothed

    def reset(self) -> None:
        self._x.reset()
        self._dx.reset()
        self._last_value = None
        self._last_time = None


class GazeSmoother:
    def __init__(self) -> None:
        self._x = OneEuroFilter()
        self._y = OneEuroFilter()
        self._last_time: float | None = None

    def update(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        if self._last_time is not None and (
            timestamp <= self._last_time or timestamp - self._last_time > 0.35
        ):
            self.reset()
        self._last_time = timestamp
        return (
            float(np.clip(self._x.filter(x, timestamp), 0.0, 1.0)),
            float(np.clip(self._y.filter(y, timestamp), 0.0, 1.0)),
        )

    def reset(self) -> None:
        self._x.reset()
        self._y.reset()
        self._last_time = None


def calibration_summary(metrics: CalibrationMetrics | None) -> str:
    if metrics is None:
        return "Sem validação disponível."
    kind = (
        "validação independente" if metrics.kind == "independent" else "validação cruzada por ponto"
    )
    return (
        f"Erro mediano de {metrics.median_px:.0f} px "
        f"({metrics.diag_fraction * 100:.1f}% da diagonal), "
        f"qualidade {metrics.label} ({kind}; n={metrics.n})."
    )


def confidence_description(confidence: float) -> str:
    return quality_label(confidence)
