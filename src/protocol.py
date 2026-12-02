"""Versioned, choice-blind research rules. Freeze before collecting a cohort."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class QualityRules:
    min_temporal_coverage: float = 0.70
    max_gap_s: float = 0.50
    min_rt_s: float = 0.30
    max_rt_s: float = 20.0
    min_aoi_accuracy: float = 0.80
    max_median_diag_fraction: float = 0.075
    max_delivery_latency_s: float = 0.250


RULES = QualityRules()
PROTOCOL = {
    "version": "attention-risk-1.0",
    "question": "Does visual attention predict risky choices beyond expected value and risk?",
    "primary_outcome": "chosen_kind == risky",
    "economic_features": [
        "delta_ev",
        "risky_variance",
        "risky_probability",
        "risky_on_left",
        "trial_order",
    ],
    "gaze_features": ["risky_dwell_share", "fixation_difference"],
    "gaze_source": "raw_unsmoothed",
    "hypothesis": "positive incremental participant-held-out predictive log-loss improvement",
    "rules": asdict(RULES),
    "hypothetical_rewards": True,
}


def canonical_json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value: dict) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def runtime_versions() -> dict:
    versions = {}
    for package in ("numpy", "opencv-python", "mediapipe", "scikit-learn", "PySide6"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def trial_quality(
    *, duration_s, temporal_coverage, max_gap_s, validation_ok, delivery_p95_s, rules=RULES
) -> list[str]:
    """No choice, side, dwell preference or outcome enters exclusion decisions."""
    reasons = []
    if duration_s is None or not rules.min_rt_s <= duration_s <= rules.max_rt_s:
        reasons.append("response_time")
    if temporal_coverage < rules.min_temporal_coverage:
        reasons.append("temporal_coverage")
    if max_gap_s > rules.max_gap_s:
        reasons.append("tracking_gap")
    if not validation_ok:
        reasons.append("independent_validation")
    if delivery_p95_s is None or delivery_p95_s > rules.max_delivery_latency_s:
        reasons.append("delivery_latency")
    return reasons


def source_fingerprint() -> str:
    from pathlib import Path

    digest = hashlib.sha256()
    root = Path(__file__).parent
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
