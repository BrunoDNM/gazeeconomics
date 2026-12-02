"""Independent spatial validation and grouped model comparison; no webcam claims."""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .analysis import assign_region
from .calibration import _valid_sample, assert_disjoint, compute_metrics, target_groups
from .protocol import RULES, runtime_versions


def spatial_report(
    predictions,
    samples,
    width,
    height,
    left_rect=(0.05, 0.2, 0.45, 0.8),
    right_rect=(0.55, 0.2, 0.95, 0.8),
):
    pred = np.asarray(predictions, dtype=float)
    targets = np.asarray([(s.target_x, s.target_y) for s in samples])
    error = np.linalg.norm((pred - targets) * [width, height], axis=1)
    actual = [assign_region(*t, left_rect, right_rect) for t in targets]
    estimated = [assign_region(*p, left_rect, right_rect) for p in pred]
    confusion = {
        a: {
            b: sum(x == a and y == b for x, y in zip(actual, estimated))
            for b in ("left", "right", "center", "off_screen")
        }
        for a in ("left", "right", "center")
    }
    by_target = defaultdict(list)
    for i, s in enumerate(samples):
        by_target[(s.target_x, s.target_y)].append(i)
    regions = {}
    for a in ("left", "right", "center"):
        idx = [i for i, x in enumerate(actual) if x == a]
        regions[a] = {
            "n": len(idx),
            "mean_px": float(error[idx].mean()) if idx else None,
            "accuracy": float(np.mean([actual[i] == estimated[i] for i in idx])) if idx else None,
        }
    point_reports = []
    for target, idx in sorted(by_target.items()):
        # RMS spread around each target's estimated centroid, NOT spatial accuracy.
        centered = (pred[idx] - pred[idx].mean(axis=0)) * [width, height]
        point_reports.append(
            {
                "target": list(target),
                "n": len(idx),
                "mean_error_px": float(error[idx].mean()),
                "jitter_rms_px": float(np.sqrt(np.mean(np.sum(centered**2, axis=1)))),
                "aoi_accuracy": float(np.mean([actual[i] == estimated[i] for i in idx])),
            }
        )
    pose = np.asarray([s.features[10:13] for s in samples]) * 45
    pose_norm = np.linalg.norm(pose, axis=1)
    pose_bins = {}
    for name, mask in {"pose_le_15deg": pose_norm <= 15, "pose_gt_15deg": pose_norm > 15}.items():
        pose_bins[name] = {
            "n": int(mask.sum()),
            "mean_px": float(error[mask].mean()) if mask.any() else None,
        }
    metrics = compute_metrics(pred, samples, width, height, "independent_unclipped").as_dict()
    aoi_ok = all(
        regions[a]["accuracy"] is not None
        and regions[a]["accuracy"] >= RULES.min_aoi_accuracy
        and len(
            {
                (s.target_x, s.target_y)
                for s in samples
                if assign_region(s.target_x, s.target_y, left_rect, right_rect) == a
            }
        )
        >= 2
        for a in ("left", "right")
    )
    return {
        "metrics": metrics,
        "error_quantiles_px": {
            str(q): float(np.quantile(error, q)) for q in (0, 0.25, 0.5, 0.75, 0.9, 0.95, 1)
        },
        "errors_px": error.tolist(),
        "regions": regions,
        "confusion": confusion,
        "points": point_reports,
        "head_pose_bins": pose_bins,
        "out_of_bounds_fraction": float(np.mean(np.any((pred < 0) | (pred > 1), axis=1))),
        "screen": [width, height],
        "units": "Qt logical pixels; not physical pixels or visual degrees",
        "aoi_rectangles": [list(left_rect), list(right_rect)],
        "pilot_validation_pass": bool(
            aoi_ok and metrics["diag_fraction"] <= RULES.max_median_diag_fraction
        ),
        "warning": "Frame counts are correlated; AOI gate is a pilot heuristic, not scientific certification.",
    }


def validate_fixed_model(model, training, independent, **rectangles):
    """Never refit on independent points. Reject target/feature overlap first."""
    train, test = list(training), list(independent)
    if not train or not test or not all(_valid_sample(s) for s in train + test):
        raise ValueError("Validação exige amostras válidas e treino conhecido.")
    assert_disjoint(train, test)
    if len({(s.target_x, s.target_y) for s in test}) < 4:
        raise ValueError("Validação independente exige pelo menos quatro alvos distintos.")
    return spatial_report(
        [model.predict_raw(s.features) for s in test],
        test,
        model.screen_width,
        model.screen_height,
        **rectangles,
    )


def compare_models(training, independent, width, height, seed=2026):
    train, test = list(training), list(independent)
    assert_disjoint(train, test)
    if not train or not test or not all(_valid_sample(s) for s in train + test):
        raise ValueError("Amostras inválidas para comparação.")
    targets = [(s.target_x, s.target_y) for s in train]
    groups = target_groups(train)
    if len(set(groups)) < 5 or len({(s.target_x, s.target_y) for s in test}) < 4:
        raise ValueError("Necessários cinco alvos de treino e quatro independentes.")
    x = np.asarray([s.features for s in train])
    y = np.asarray(targets)
    xt = np.asarray([s.features for s in test])
    weights = np.asarray([s.quality for s in train])
    candidates = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "polynomial_ridge": make_pipeline(
            StandardScaler(),
            PolynomialFeatures(2, include_bias=False),
            StandardScaler(),
            Ridge(alpha=10.0),
        ),
        "random_forest": make_pipeline(
            RandomForestRegressor(
                n_estimators=100, min_samples_leaf=5, max_depth=12, random_state=seed, n_jobs=1
            )
        ),
    }
    reports = {}
    cv_scores = {}
    for name, estimator in candidates.items():
        prediction = np.empty_like(y)
        weight_key = next(reversed(estimator.named_steps)) + "__sample_weight"
        for tr, va in GroupKFold(min(5, len(set(groups)))).split(x, y, groups):
            fitted = clone(estimator).fit(x[tr], y[tr], **{weight_key: weights[tr]})
            prediction[va] = fitted.predict(x[va])
        cv_error = np.linalg.norm((prediction - y) * [width, height], axis=1)
        # Each target contributes equally to model selection.
        cv_scores[name] = float(np.mean([cv_error[groups == g].mean() for g in set(groups)]))
        estimator.fit(x, y, **{weight_key: weights})
        started = time.perf_counter()
        predicted = estimator.predict(xt)
        prediction_ms = (time.perf_counter() - started) * 1000 / len(test)
        reports[name] = {
            "train_group_cv_mean_px": cv_scores[name],
            "test": spatial_report(predicted, test, width, height),
            "batch_prediction_ms_per_row": prediction_ms,
            "parameters": str(estimator),
        }
    selected = min(cv_scores, key=cv_scores.get)
    return {
        "seed": seed,
        "selected_by_training_cv_only": selected,
        "models": reports,
        "train_rows": len(train),
        "test_rows": len(test),
        "versions": runtime_versions(),
        "neural_network": "not fitted: no independent human cohort; adjacent frames do not justify a PyTorch network",
        "deployment": "desktop remains Ridge; alternative models are offline benchmarks",
        "test_policy": "Report once after freezing pipeline; choosing again by test errors invalidates this holdout.",
    }
