"""Participant-held-out prediction and participant cluster bootstrap.

Estimates are associational. Bootstrap intervals describe sampling variability;
small-cohort synthetic runs are software checks, never empirical findings.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .analysis import MAX_SAMPLE_GAP_S, _usable, analyze_trial_gaze, detect_fixations
from .protocol import PROTOCOL, RULES, fingerprint, trial_quality

ECONOMIC = ["delta_ev", "risky_variance", "risky_probability", "risky_on_left", "trial_order"]
OCULAR = ["risky_dwell_share", "fixation_difference"]


def derive_trial(record, participant_id, rules=RULES):
    raw = [replace(p, x=p.raw_x, y=p.raw_y) for p in record.gaze_points]
    metrics = analyze_trial_gaze(raw, record.left_rect, record.right_rect)
    fixations = detect_fixations(raw, record.left_rect, record.right_rect)
    duration = record.duration_s
    usable_intervals = [
        (a.t_offset, b.t_offset)
        for a, b in zip(raw, raw[1:])
        if _usable(a) and _usable(b) and 0 < b.t_offset - a.t_offset <= MAX_SAMPLE_GAP_S
    ]
    # Longest uncovered interval includes trial boundaries and invalid/stale segments.
    gaps = []
    last = 0.0
    for start, end in usable_intervals:
        gaps.append(max(0.0, start - last))
        last = end
    gaps.append(max(0.0, (duration or 0) - last))
    coverage = metrics.total_dwell_s / duration if duration and duration > 0 else 0.0
    latencies = [p.delivery_latency_s for p in raw if p.delivery_latency_s is not None]
    latency = float(np.percentile(latencies, 95)) if latencies else None
    validation = record.research_metadata.get("validation") or {}
    reasons = trial_quality(
        duration_s=duration,
        temporal_coverage=coverage,
        max_gap_s=max(gaps, default=0),
        validation_ok=bool(validation.get("pilot_validation_pass")),
        delivery_p95_s=latency,
        rules=rules,
    )
    if (
        record.research_metadata.get("protocol_sha256") != fingerprint(PROTOCOL)
        or not record.calibration_id
    ):
        reasons.append("missing_or_different_provenance")
    risky_left = record.trial.risky_on_left
    risky_dwell = metrics.left_dwell_s if risky_left else metrics.right_dwell_s
    safe_dwell = metrics.right_dwell_s if risky_left else metrics.left_dwell_s
    risky_fix = metrics.left_fixations if risky_left else metrics.right_fixations
    safe_fix = metrics.right_fixations if risky_left else metrics.left_fixations
    if risky_dwell + safe_dwell <= 0:
        reasons.append("no_observed_option_dwell")
    return {
        "trial_id": record.trial_id,
        "session_id": record.session_id,
        "participant_id": participant_id,
        "calibration_id": record.calibration_id,
        "synthetic": record.is_synthetic,
        "choice": int(record.chosen_kind == "risky") if record.chosen_kind else None,
        "status": record.status,
        "response_time_s": record.decision_time_s,
        "duration_s": duration,
        "delta_ev": record.trial.risky.expected_value - record.trial.safe.expected_value,
        "safe_ev": record.trial.safe.expected_value,
        "risky_ev": record.trial.risky.expected_value,
        "safe_variance": record.trial.safe.variance,
        "risky_variance": record.trial.risky.variance,
        "risky_probability": record.trial.risky.probability,
        "risky_on_left": int(risky_left),
        "trial_order": record.trial.index,
        "risky_dwell_share": risky_dwell / (risky_dwell + safe_dwell)
        if risky_dwell + safe_dwell > 0
        else None,
        "fixation_difference": risky_fix - safe_fix,
        "raw_left_dwell_s": metrics.left_dwell_s,
        "raw_right_dwell_s": metrics.right_dwell_s,
        "raw_left_fixations": metrics.left_fixations,
        "raw_right_fixations": metrics.right_fixations,
        "raw_left_fixation_duration_s": sum(f.duration_s for f in fixations if f.region == "left"),
        "raw_right_fixation_duration_s": sum(
            f.duration_s for f in fixations if f.region == "right"
        ),
        "temporal_coverage": min(1.0, coverage),
        "longest_gap_s": max(gaps, default=0),
        "delivery_p95_s": latency,
        "eligible": not reasons,
        "exclusion_reasons": ";".join(reasons),
        "protocol_sha256": record.research_metadata.get("protocol_sha256"),
    }


def _pipeline(n_features, individual=False):
    if individual:
        transform = ColumnTransformer(
            [
                ("continuous", StandardScaler(), list(range(n_features))),
                ("individual", OneHotEncoder(handle_unknown="ignore"), [n_features]),
            ]
        )
    else:
        transform = StandardScaler()
    return make_pipeline(transform, LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs"))


def _scores(y, p):
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
        "accuracy": float(np.mean((p >= 0.5) == y)),
    }


def _cluster_interval(values, groups, rng, repetitions):
    unique = np.unique(groups)
    draws = []
    indices = {group: np.flatnonzero(groups == group) for group in unique}
    for _ in range(repetitions):
        selected = rng.choice(unique, len(unique), replace=True)
        idx = np.concatenate([indices[g] for g in selected])
        draws.append(np.mean(values[idx]))
    return list(map(float, np.quantile(draws, [0.025, 0.975]))) if draws else None


def analyze_choices(rows, *, seed=2026, bootstrap=200, min_participants=5):
    data = [
        r for r in rows if r["eligible"] and r["status"] == "completed" and r["choice"] is not None
    ]
    all_modes = {r["synthetic"] for r in rows}
    if len(all_modes) > 1:
        raise ValueError("Separe dados reais e sintéticos antes da análise.")
    report = {
        "input_trials": len(rows),
        "included_trials": len(data),
        "seed": seed,
        "bootstrap_repetitions": bootstrap,
        "synthetic": next(iter(all_modes), None),
        "exclusions": {},
        "interpretation": "prediction/association; attention may reflect emerging choice; no causal inference",
    }
    for r in rows:
        for reason in r["exclusion_reasons"].split(";"):
            if reason:
                report["exclusions"][reason] = report["exclusions"].get(reason, 0) + 1
    participants = sorted({r["participant_id"] for r in data})
    report["participants"] = len(participants)
    if len(participants) < min_participants or len({r["choice"] for r in data}) < 2:
        return dict(
            report,
            status="insufficient_data",
            required=f">={min_participants} participants and both choices",
        )
    groups = np.asarray([r["participant_id"] for r in data])
    y = np.asarray([r["choice"] for r in data])
    participant_indices = {
        participant: np.flatnonzero(groups == participant) for participant in participants
    }
    participant_codes = {participant: i for i, participant in enumerate(participants)}
    rng = np.random.default_rng(seed)
    oof = {}
    fold_records = []
    diagnostics = []
    specs = {"economic": ECONOMIC, "economic_gaze": ECONOMIC + OCULAR}
    allow_individual = len(participants) >= 30 and min(sum(groups == g) for g in participants) >= 20
    if allow_individual:
        specs["individual_effects"] = ECONOMIC + OCULAR
    else:
        report["individual_effects"] = (
            "not fitted: requires >=30 participants, >=20 included trials each"
        )
    splits = list(GroupKFold(min(5, len(participants))).split(np.zeros(len(y)), y, groups))
    if any(len(set(y[tr])) < 2 for tr, _ in splits):
        return dict(report, status="insufficient_class_variation_in_training_folds")
    for fold, (tr, te) in enumerate(splits):
        fold_records.append(
            {
                "fold": fold,
                "train_participants": sorted(set(groups[tr])),
                "test_participants": sorted(set(groups[te])),
                "train_n": len(tr),
                "test_n": len(te),
            }
        )
    models = {}
    for name, features in specs.items():
        individual = name == "individual_effects"
        x = np.asarray([[r[f] for f in features] for r in data], dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Covariáveis não finitas.")
        if individual:
            # Numeric participant codes; all held-out codes map to zero individual effect.
            code = np.asarray([participant_codes[g] for g in groups])[:, None]
            x = np.column_stack((x, code))
        p = np.empty(len(y))
        for fold, (tr, te) in enumerate(splits):
            fitted = _pipeline(len(features), individual)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                fitted.fit(x[tr], y[tr])
            diagnostics.extend(f"{name} fold {fold}: {w.message}" for w in caught)
            p[te] = fitted.predict_proba(x[te])[:, 1]
        oof[name] = p
        full = _pipeline(len(features), individual).fit(x, y)
        model_report = {
            "features": features,
            "held_out": _scores(y, p),
            "coefficients_standardized": full[-1].coef_[0, : len(features)].tolist(),
            "intercept": float(full[-1].intercept_[0]),
            "regularization_C": 1.0,
            "training_design_condition_number": float(np.linalg.cond(x[:, : len(features)])),
            "n_features": len(features),
            "design_rank": int(np.linalg.matrix_rank(x[:, : len(features)])),
            "fit_iterations": int(full[-1].n_iter_[0]),
        }
        # Resample entire participants and refit. Intervals are descriptive, penalized, not Wald p-values.
        coeff = []
        if not individual:
            for _ in range(bootstrap):
                draw = rng.choice(participants, len(participants), replace=True)
                idx = np.concatenate([participant_indices[g] for g in draw])
                if len(set(y[idx])) < 2:
                    continue
                boot = _pipeline(len(features)).fit(x[idx], y[idx])
                # Convert to original covariate units for comparable bootstrap scales.
                coeff.append(boot[-1].coef_[0] / boot[0].scale_)
            model_report["coefficients_original_units"] = (
                full[-1].coef_[0] / full[0].scale_
            ).tolist()
            model_report["coefficient_cluster_bootstrap_95ci"] = (
                np.quantile(coeff, [0.025, 0.975], axis=0).T.tolist() if coeff else None
            )
            model_report["successful_bootstrap_refits"] = len(coeff)
        calibration = []
        for low in np.arange(0, 1, 0.2):
            mask = (p >= low) & (p < low + 0.2)
            calibration.append(
                {
                    "bin": [float(low), float(low + 0.2)],
                    "n": int(mask.sum()),
                    "predicted": float(p[mask].mean()) if mask.any() else None,
                    "observed": float(y[mask].mean()) if mask.any() else None,
                }
            )
        model_report["calibration_bins"] = calibration
        if individual:
            model_report["effect_type"] = (
                "regularized individual intercepts; unseen participants get zero intercept adjustment; no hierarchical variance estimate"
            )
        models[name] = model_report
    p0 = np.clip(oof["economic"], 1e-12, 1 - 1e-12)
    p1 = np.clip(oof["economic_gaze"], 1e-12, 1 - 1e-12)
    losses0 = -(y * np.log(p0) + (1 - y) * np.log(1 - p0))
    losses1 = -(y * np.log(p1) + (1 - y) * np.log(1 - p1))
    improvement = losses0 - losses1
    return dict(
        report,
        status="computed",
        models=models,
        folds=fold_records,
        diagnostics=diagnostics,
        risky_fraction=float(y.mean()),
        improvement_log_loss=float(improvement.mean()),
        improvement_cluster_bootstrap_95ci=_cluster_interval(improvement, groups, rng, bootstrap),
        interval_limit="OOF prediction interval conditional on fixed folds; overlapping training folds induce dependence",
        oof_predictions=[
            {
                "trial_id": r["trial_id"],
                "participant_id": r["participant_id"],
                "y": int(y[i]),
                **{name: float(p[i]) for name, p in oof.items()},
            }
            for i, r in enumerate(data)
        ],
    )
