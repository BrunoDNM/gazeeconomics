"""Attention metrics, fixation detection and session summaries.

Fixations use an I-DT (dispersion-threshold) algorithm:
* only samples with quality >= 0.45 and valid coordinates are used;
* consecutive samples separated by more than 150 ms break a fixation;
* a fixation needs at least 3 samples and 120 ms;
* horizontal/vertical dispersion must stay within 3.5%/4.5% of the screen.

These are approximate webcam metrics, not clinical eye-tracking measurements.
"""

from __future__ import annotations

import csv
import io
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .models import GazePoint, quality_label

if TYPE_CHECKING:
    from .experiment import TrialRecord

Rect = tuple[float, float, float, float]

USABLE_QUALITY = 0.45
HIGH_QUALITY = 0.65
MAX_SAMPLE_GAP_S = 0.15
MIN_FIXATION_DURATION_S = 0.12
MIN_FIXATION_SAMPLES = 3
FIXATION_DISPERSION_X = 0.035
FIXATION_DISPERSION_Y = 0.045


def assign_region(x: float, y: float, left_rect: Rect, right_rect: Rect) -> str:
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return "off_screen"
    if _point_in_rect(x, y, left_rect):
        return "left"
    if _point_in_rect(x, y, right_rect):
        return "right"
    return "center"


def _point_in_rect(x: float, y: float, rect: Rect) -> bool:
    x0, y0, x1, y1 = rect
    return min(x0, x1) <= x <= max(x0, x1) and min(y0, y1) <= y <= max(y0, y1)


@dataclass
class Fixation:
    start_s: float
    end_s: float
    x: float
    y: float
    region: str

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class TrialMetrics:
    left_dwell_s: float = 0.0
    right_dwell_s: float = 0.0
    center_dwell_s: float = 0.0
    total_dwell_s: float = 0.0
    left_fixations: int = 0
    right_fixations: int = 0
    center_fixations: int = 0
    total_fixations: int = 0
    sample_count: int = 0
    valid_gaze_samples: int = 0
    usable_samples: int = 0
    high_quality_samples: int = 0
    face_missing_samples: int = 0
    usable_quality_ratio: float = 0.0
    high_quality_ratio: float = 0.0
    mean_quality: float = 0.0
    dominant_region: str = "indefinida"
    quality_label: str = "insuficiente"
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict:
        return {
            "left_dwell_s": self.left_dwell_s,
            "right_dwell_s": self.right_dwell_s,
            "center_dwell_s": self.center_dwell_s,
            "total_dwell_s": self.total_dwell_s,
            "left_fixations": self.left_fixations,
            "right_fixations": self.right_fixations,
            "center_fixations": self.center_fixations,
            "total_fixations": self.total_fixations,
            "sample_count": self.sample_count,
            "valid_gaze_samples": self.valid_gaze_samples,
            "usable_samples": self.usable_samples,
            "high_quality_samples": self.high_quality_samples,
            "face_missing_samples": self.face_missing_samples,
            "usable_quality_ratio": self.usable_quality_ratio,
            "high_quality_ratio": self.high_quality_ratio,
            "mean_quality": self.mean_quality,
            "dominant_region": self.dominant_region,
            "quality_label": self.quality_label,
            "notes": list(self.notes),
        }


def _usable(point: GazePoint) -> bool:
    return (
        point.x is not None
        and point.y is not None
        and math.isfinite(point.x)
        and math.isfinite(point.y)
        and math.isfinite(point.t_offset)
        and math.isfinite(point.quality)
        and 0.0 <= point.x <= 1.0
        and 0.0 <= point.y <= 1.0
        and point.quality >= USABLE_QUALITY
    )


def dwell_times(
    samples: Sequence[GazePoint], left_rect: Rect, right_rect: Rect
) -> dict[str, float]:
    """Integrate time in each region.

    Only intervals bounded by two usable samples no more than 150 ms apart are
    integrated.  The interval is assigned to the region at its midpoint.  Low
    quality and missing-face intervals are therefore *not* imputed.
    """

    totals = {"left": 0.0, "right": 0.0, "center": 0.0, "off_screen": 0.0}
    for previous, current in zip(samples, samples[1:]):
        if not (_usable(previous) and _usable(current)):
            continue
        dt = current.t_offset - previous.t_offset
        if not (0.0 < dt <= MAX_SAMPLE_GAP_S):
            continue
        mid_x = (float(previous.x) + float(current.x)) / 2.0  # type: ignore[arg-type]
        mid_y = (float(previous.y) + float(current.y)) / 2.0  # type: ignore[arg-type]
        region = assign_region(mid_x, mid_y, left_rect, right_rect)
        totals[region] = totals.get(region, 0.0) + dt
    return totals


def _usable_runs(samples: Sequence[GazePoint]) -> list[list[GazePoint]]:
    runs: list[list[GazePoint]] = []
    current: list[GazePoint] = []
    previous_t: float | None = None
    for sample in samples:
        if not _usable(sample):
            if current:
                runs.append(current)
            current = []
            previous_t = None
            continue
        if previous_t is not None and not (0 < sample.t_offset - previous_t <= MAX_SAMPLE_GAP_S):
            if current:
                runs.append(current)
            current = []
        current.append(sample)
        previous_t = sample.t_offset
    if current:
        runs.append(current)
    return runs


def detect_fixations(
    samples: Sequence[GazePoint],
    left_rect: Rect,
    right_rect: Rect,
    *,
    dispersion_x: float = FIXATION_DISPERSION_X,
    dispersion_y: float = FIXATION_DISPERSION_Y,
    min_duration_s: float = MIN_FIXATION_DURATION_S,
    min_samples: int = MIN_FIXATION_SAMPLES,
) -> list[Fixation]:
    """Approximate I-DT fixation detection; see module docstring."""

    fixations: list[Fixation] = []
    for run in _usable_runs(samples):
        i = 0
        while i < len(run):
            j = i
            while j + 1 < len(run):
                candidate = run[i : j + 2]
                xs = [float(p.x) for p in candidate]  # type: ignore[arg-type]
                ys = [float(p.y) for p in candidate]  # type: ignore[arg-type]
                if max(xs) - min(xs) <= dispersion_x and max(ys) - min(ys) <= dispersion_y:
                    j += 1
                else:
                    break
            duration = run[j].t_offset - run[i].t_offset
            if (j - i + 1) >= min_samples and duration >= min_duration_s:
                window = run[i : j + 1]
                xs = [float(p.x) for p in window]  # type: ignore[arg-type]
                ys = [float(p.y) for p in window]  # type: ignore[arg-type]
                center_x = sum(xs) / len(xs)
                center_y = sum(ys) / len(ys)
                fixations.append(
                    Fixation(
                        start_s=run[i].t_offset,
                        end_s=run[j].t_offset,
                        x=center_x,
                        y=center_y,
                        region=assign_region(center_x, center_y, left_rect, right_rect),
                    )
                )
                i = j + 1
            else:
                i += 1
    return fixations


def analyze_trial_gaze(
    samples: Sequence[GazePoint],
    left_rect: Rect,
    right_rect: Rect,
    *,
    usable_threshold: float = USABLE_QUALITY,
) -> TrialMetrics:
    total = len(samples)
    if total == 0:
        metrics = TrialMetrics(
            notes=("Nenhuma amostra de olhar foi registrada nesta tentativa.",),
            quality_label="insuficiente",
        )
        return metrics

    dwell = dwell_times(samples, left_rect, right_rect)
    fixations = detect_fixations(samples, left_rect, right_rect)
    valid = [
        sample
        for sample in samples
        if sample.x is not None
        and sample.y is not None
        and math.isfinite(sample.x)
        and math.isfinite(sample.y)
    ]
    usable = [sample for sample in valid if sample.quality >= usable_threshold]
    high = [sample for sample in valid if sample.quality >= HIGH_QUALITY]
    missing = sum(1 for sample in samples if sample.x is None or sample.y is None)
    mean_quality = sum(sample.quality for sample in valid) / len(valid) if valid else 0.0
    usable_ratio = len(usable) / total
    high_ratio = len(high) / total
    left_fix = sum(1 for fixation in fixations if fixation.region == "left")
    right_fix = sum(1 for fixation in fixations if fixation.region == "right")
    center_fix = len(fixations) - left_fix - right_fix
    total_dwell = sum(
        dwell.get(region, 0.0) for region in ("left", "right", "center", "off_screen")
    )
    if total_dwell < 0.1:
        dominant = "indefinida"
    else:
        dominant = max(("left", "right", "center"), key=lambda region: dwell.get(region, 0.0))

    if usable_ratio >= 0.65 and mean_quality >= 0.60:
        label = "boa"
    elif usable_ratio >= 0.35:
        label = "moderada"
    elif usable_ratio > 0:
        label = "limitada"
    else:
        label = "insuficiente"

    notes: list[str] = []
    if usable_ratio < 0.35:
        notes.append("Cobertura de boa qualidade baixa; atenção estimada é frágil.")
    if missing / total > 0.25:
        notes.append("Rosto ausente em mais de 25% das amostras.")
    if total_dwell < 0.2:
        notes.append("Pouco tempo de olhar válido integrado.")
    if dominant == "center" and total_dwell >= 0.2:
        notes.append("A maior parte do tempo observado ficou fora das alternativas.")
    notes.append("Contagem de fixações aproximada (I-DT) para webcam.")

    return TrialMetrics(
        left_dwell_s=dwell.get("left", 0.0),
        right_dwell_s=dwell.get("right", 0.0),
        center_dwell_s=dwell.get("center", 0.0),
        total_dwell_s=total_dwell,
        left_fixations=left_fix,
        right_fixations=right_fix,
        center_fixations=center_fix,
        total_fixations=len(fixations),
        sample_count=total,
        valid_gaze_samples=len(valid),
        usable_samples=len(usable),
        high_quality_samples=len(high),
        face_missing_samples=missing,
        usable_quality_ratio=usable_ratio,
        high_quality_ratio=high_ratio,
        mean_quality=mean_quality,
        dominant_region=dominant,
        quality_label=label,
        notes=tuple(notes),
    )


@dataclass
class SessionSummary:
    total_trials: int
    completed_trials: int
    timed_out_trials: int
    safe_choices: int
    risky_choices: int
    risky_frequency: float | None
    mean_decision_time_s: float | None
    median_decision_time_s: float | None
    left_dwell_s: float
    right_dwell_s: float
    center_dwell_s: float
    total_fixations: int
    left_fixations: int
    right_fixations: int
    mean_quality: float
    usable_quality_ratio: float
    limited_quality_trials: int
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "total_trials": self.total_trials,
            "completed_trials": self.completed_trials,
            "timed_out_trials": self.timed_out_trials,
            "safe_choices": self.safe_choices,
            "risky_choices": self.risky_choices,
            "risky_frequency": self.risky_frequency,
            "mean_decision_time_s": self.mean_decision_time_s,
            "median_decision_time_s": self.median_decision_time_s,
            "left_dwell_s": self.left_dwell_s,
            "right_dwell_s": self.right_dwell_s,
            "center_dwell_s": self.center_dwell_s,
            "total_fixations": self.total_fixations,
            "left_fixations": self.left_fixations,
            "right_fixations": self.right_fixations,
            "mean_quality": self.mean_quality,
            "usable_quality_ratio": self.usable_quality_ratio,
            "limited_quality_trials": self.limited_quality_trials,
            "notes": list(self.notes),
        }


def summarize_trials(records: Sequence[Any]) -> SessionSummary:
    """Aggregate trial records (objects with ``trial``/``chosen_kind`` etc.)."""

    completed = [
        record for record in records if record.status == "completed" and record.chosen_kind
    ]
    risky = sum(1 for record in completed if record.chosen_kind == "risky")
    safe = len(completed) - risky
    times = [record.decision_time_s for record in completed if record.decision_time_s is not None]
    total_samples = sum(record.metrics.sample_count for record in records)
    usable_samples = sum(record.metrics.usable_samples for record in records)
    quality_weighted = sum(
        record.metrics.mean_quality * record.metrics.valid_gaze_samples for record in records
    )
    valid_samples = sum(record.metrics.valid_gaze_samples for record in records)
    limited = sum(
        1 for record in records if record.metrics.quality_label in ("limitada", "insuficiente")
    )
    notes: list[str] = []
    if total_samples and usable_samples / total_samples < 0.35:
        notes.append("Menos de 35% das amostras tiveram qualidade utilizável.")
    if limited:
        notes.append(f"{limited} tentativa(s) tiveram rastreamento limitado/insuficiente.")
    notes.append("Métricas de atenção são aproximadas e não substituem eye tracking validado.")
    return SessionSummary(
        total_trials=len(records),
        completed_trials=len(completed),
        timed_out_trials=sum(1 for record in records if record.status == "timeout"),
        safe_choices=safe,
        risky_choices=risky,
        risky_frequency=(risky / len(completed)) if completed else None,
        mean_decision_time_s=(sum(times) / len(times)) if times else None,
        median_decision_time_s=(float(statistics.median(times)) if times else None),
        left_dwell_s=sum(record.metrics.left_dwell_s for record in records),
        right_dwell_s=sum(record.metrics.right_dwell_s for record in records),
        center_dwell_s=sum(record.metrics.center_dwell_s for record in records),
        total_fixations=sum(record.metrics.total_fixations for record in records),
        left_fixations=sum(record.metrics.left_fixations for record in records),
        right_fixations=sum(record.metrics.right_fixations for record in records),
        mean_quality=(quality_weighted / valid_samples) if valid_samples else 0.0,
        usable_quality_ratio=(usable_samples / total_samples) if total_samples else 0.0,
        limited_quality_trials=limited,
        notes=tuple(notes),
    )


def _escape_csv(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def trials_to_csv(records: Sequence[TrialRecord], extra_metadata: dict | None = None) -> str:
    """Serialize trial-level aggregates (not raw gaze) to CSV text."""

    stream = io.StringIO()
    writer = csv.writer(stream)
    metadata = extra_metadata or {}
    for key, value in metadata.items():
        writer.writerow([_escape_csv(key), _escape_csv(value)])
    if metadata:
        writer.writerow([])
    writer.writerow(
        [
            "trial_index",
            "started_at",
            "ended_at",
            "left_kind",
            "left_amount",
            "left_probability",
            "right_kind",
            "right_amount",
            "right_probability",
            "chosen_kind",
            "chosen_side",
            "status",
            "decision_time_s",
            "left_dwell_s",
            "right_dwell_s",
            "center_dwell_s",
            "left_fixations",
            "right_fixations",
            "total_fixations",
            "dominant_region",
            "mean_quality",
            "usable_quality_ratio",
            "quality_label",
            "synthetic",
        ]
    )
    for record in records:
        trial = record.trial
        left = trial.left
        right = trial.right
        writer.writerow(
            [
                trial.index,
                record.started_at,
                _escape_csv(record.ended_at),
                left.kind,
                left.amount,
                left.probability,
                right.kind,
                right.amount,
                right.probability,
                _escape_csv(record.chosen_kind),
                _escape_csv(record.chosen_side),
                record.status,
                _escape_csv(record.decision_time_s),
                record.metrics.left_dwell_s,
                record.metrics.right_dwell_s,
                record.metrics.center_dwell_s,
                record.metrics.left_fixations,
                record.metrics.right_fixations,
                record.metrics.total_fixations,
                record.metrics.dominant_region,
                record.metrics.mean_quality,
                record.metrics.usable_quality_ratio,
                record.metrics.quality_label,
                int(record.is_synthetic),
            ]
        )
    return stream.getvalue()


def quality_text(metrics: TrialMetrics) -> str:
    return (
        f"qualidade {quality_label(metrics.mean_quality).lower()}; "
        f"cobertura utilizável {metrics.usable_quality_ratio * 100:.0f}%"
    )
