"""Economic decision trials and per-trial gaze recording."""

from __future__ import annotations

import math
import random
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .analysis import Rect, TrialMetrics, analyze_trial_gaze, assign_region
from .models import GazePoint, GazeSample


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def format_brl(amount: float) -> str:
    if abs(amount - round(amount)) < 1e-9:
        return f"R$ {int(round(amount))}"
    return f"R$ {amount:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


@dataclass(frozen=True)
class Alternative:
    kind: str  # "safe" or "risky"
    amount: float
    probability: float

    def __post_init__(self) -> None:
        if self.kind not in ("safe", "risky"):
            raise ValueError("Tipo de alternativa inválido.")
        if not math.isfinite(self.amount) or self.amount < 0:
            raise ValueError("Recompensa não pode ser negativa.")
        if not (0.0 <= self.probability <= 1.0):
            raise ValueError("Probabilidade fora de [0, 1].")

    @property
    def expected_value(self) -> float:
        return self.amount * self.probability

    @property
    def variance(self) -> float:
        return self.amount**2 * self.probability * (1 - self.probability)

    @property
    def title(self) -> str:
        return "Segura" if self.kind == "safe" else "Arriscada"

    @property
    def primary_text(self) -> str:
        if self.kind == "safe":
            return format_brl(self.amount)
        return f"{self.probability * 100:.0f}% de chance"

    @property
    def secondary_text(self) -> str:
        if self.kind == "safe":
            return "com certeza"
        losing = f"{format_brl(0)}"
        return f"de {format_brl(self.amount)}; {100 - self.probability * 100:.0f}% de {losing}"

    @property
    def full_description(self) -> str:
        if self.kind == "safe":
            return f"{format_brl(self.amount)} com certeza"
        return (
            f"{self.probability * 100:.0f}% de chance de {format_brl(self.amount)} "
            f"e {100 - self.probability * 100:.0f}% de chance de {format_brl(0)}"
        )


@dataclass(frozen=True)
class TrialConfig:
    safe_amount: float
    risky_amount: float
    risky_probability: float


@dataclass(frozen=True)
class Trial:
    index: int
    safe: Alternative
    risky: Alternative
    safe_on_left: bool
    trial_uid: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def left(self) -> Alternative:
        return self.safe if self.safe_on_left else self.risky

    @property
    def right(self) -> Alternative:
        return self.risky if self.safe_on_left else self.safe

    def kind_on_side(self, side: str) -> str | None:
        if side == "left":
            return self.left.kind
        if side == "right":
            return self.right.kind
        return None

    @property
    def risky_on_left(self) -> bool:
        return not self.safe_on_left


# 3 probabilities x 2 prize scales x 2 EV advantages. Each participant sees
# all 12 cells once. Safe EV is 80%/120% of risky EV, six of each direction.
DEFAULT_CONFIGS: tuple[TrialConfig, ...] = tuple(
    TrialConfig(round(amount * probability * ratio, 2), amount, probability)
    for probability in (0.25, 0.50, 0.75)
    for amount in (80.0, 160.0)
    for ratio in (0.8, 1.2)
)


def generate_trials(
    configs: Sequence[TrialConfig] | None = None,
    rng: random.Random | None = None,
) -> list[Trial]:
    """Generate trials with balanced, randomized side assignment.

    Half (random extra side for odd counts) of the safe alternatives appear on the left.  The
    order of those sides is shuffled, so side assignment is random but not
    systematically confounded with trial count.
    """

    configs = list(configs or DEFAULT_CONFIGS)
    generator = rng or random.Random()
    validate_reward_configs(configs)
    left_count = len(configs) // 2 + (generator.randrange(2) if len(configs) % 2 else 0)
    sides = [True] * left_count + [False] * (len(configs) - left_count)
    generator.shuffle(sides)
    generator.shuffle(configs)
    trials: list[Trial] = []
    for index, (config, safe_on_left) in enumerate(zip(configs, sides), start=1):
        if config.risky_probability < 0 or config.risky_probability > 1:
            raise ValueError("Probabilidade inválida na configuração.")
        safe = Alternative("safe", float(config.safe_amount), 1.0)
        risky = Alternative("risky", float(config.risky_amount), float(config.risky_probability))
        trials.append(
            Trial(
                index=index,
                safe=safe,
                risky=risky,
                safe_on_left=bool(safe_on_left),
            )
        )
    return trials


class TrialGazeRecorder:
    """Collects every gaze sample while a trial is on screen."""

    def __init__(
        self,
        start_monotonic: float,
        left_rect: Rect,
        right_rect: Rect,
        *,
        is_synthetic: bool = False,
    ) -> None:
        self.start_monotonic = start_monotonic
        self.left_rect = left_rect
        self.right_rect = right_rect
        self.is_synthetic = is_synthetic
        self.samples: list[GazePoint] = []
        self._finished = False

    def add_sample(self, sample: GazeSample) -> None:
        if self._finished:
            return
        if sample.synthetic != self.is_synthetic:
            raise ValueError("Amostra real e sintética não podem ser misturadas.")
        if not math.isfinite(sample.t) or sample.t < self.start_monotonic:
            return
        if not math.isfinite(sample.quality) or not 0 <= sample.quality <= 1:
            raise ValueError("Qualidade inválida.")
        offset = sample.t - self.start_monotonic
        if self.samples and offset <= self.samples[-1].t_offset:
            return
        if (
            sample.face_visible
            and sample.x is not None
            and sample.y is not None
            and math.isfinite(sample.x)
            and math.isfinite(sample.y)
            and 0 <= sample.x <= 1
            and 0 <= sample.y <= 1
        ):
            region = assign_region(sample.x, sample.y, self.left_rect, self.right_rect)
            point = GazePoint(
                t_offset=offset,
                quality=float(sample.quality),
                x=float(sample.x),
                y=float(sample.y),
                region=region,
            )
        else:
            point = GazePoint(
                t_offset=offset,
                quality=float(sample.quality),
                x=None,
                y=None,
                region="unavailable",
            )
        point.raw_x, point.raw_y = sample.raw_x, sample.raw_y
        point.head_pose = sample.head_pose
        point.invalid_reason = sample.invalid_reason
        point.processing_latency_s = (
            max(0.0, sample.processed_at - sample.t) if sample.processed_at is not None else None
        )
        point.delivery_latency_s = max(0.0, time.monotonic() - sample.t)
        self.samples.append(point)

    def finish(self) -> list[GazePoint]:
        self._finished = True
        return self.samples


@dataclass
class TrialRecord:
    session_id: str
    trial: Trial
    started_at: str
    ended_at: str | None
    chosen_kind: str | None
    chosen_side: str | None
    decision_time_s: float | None
    status: str
    metrics: TrialMetrics
    gaze_points: list[GazePoint]
    left_rect: Rect
    right_rect: Rect
    is_synthetic: bool = False

    calibration_id: str | None = None
    research_metadata: dict = field(default_factory=dict)
    duration_s: float | None = None

    @property
    def trial_id(self) -> str:
        return self.trial.trial_uid

    @property
    def chosen_option(self) -> Alternative | None:
        if self.chosen_kind == "safe":
            return self.trial.safe
        if self.chosen_kind == "risky":
            return self.trial.risky
        return None


def finalize_trial(
    *,
    session_id: str,
    trial: Trial,
    started_at: str,
    ended_at: str,
    start_monotonic: float,
    end_monotonic: float,
    recorder: TrialGazeRecorder,
    chosen_side: str | None,
    is_synthetic: bool = False,
    status: str | None = None,
) -> TrialRecord:
    """Freeze gaze metrics and choice data for one trial."""

    if chosen_side not in (None, "left", "right"):
        raise ValueError("Lado escolhido inválido.")
    chosen_kind = trial.kind_on_side(chosen_side) if chosen_side else None
    resolution = status or ("completed" if chosen_kind else "timeout")
    if (
        not math.isfinite(end_monotonic)
        or end_monotonic < start_monotonic
        or start_monotonic != recorder.start_monotonic
    ):
        raise ValueError("Relógio da tentativa inválido.")
    samples = [p for p in recorder.finish() if p.t_offset <= end_monotonic - start_monotonic]
    metrics = analyze_trial_gaze(samples, recorder.left_rect, recorder.right_rect)
    decision = max(0.0, end_monotonic - start_monotonic) if chosen_kind else None
    return TrialRecord(
        session_id=session_id,
        trial=trial,
        started_at=started_at,
        ended_at=ended_at,
        chosen_kind=chosen_kind,
        chosen_side=chosen_side,
        decision_time_s=decision,
        status=resolution,
        metrics=metrics,
        gaze_points=samples,
        left_rect=recorder.left_rect,
        right_rect=recorder.right_rect,
        is_synthetic=is_synthetic,
        duration_s=end_monotonic - start_monotonic,
    )


def validate_reward_configs(configs: Sequence[TrialConfig]) -> None:
    for config in configs:
        if config.safe_amount <= 0 or config.risky_amount <= 0:
            raise ValueError("Recompensas devem ser positivas.")
        if not math.isfinite(config.risky_probability) or not (0 < config.risky_probability < 1):
            raise ValueError("Probabilidade arriscada deve estar entre 0 e 1.")
