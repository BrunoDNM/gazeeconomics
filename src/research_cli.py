"""Reproducible offline research commands. Run: python -m src.research_cli --help."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
from dataclasses import asdict, replace
from pathlib import Path

from .demo import build_demo_calibration
from .filtering import compare_smoothing
from .protocol import PROTOCOL, RULES, fingerprint, runtime_versions
from .statistics import analyze_choices, derive_trial
from .storage import Storage
from .validation import compare_models, validate_fixed_model


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    if os.name == "posix":
        path.chmod(0o600)


def benchmark(result, synthetic):
    model = result.model
    reports = compare_models(
        result.train_samples, result.validation_samples, model.screen_width, model.screen_height
    )
    reports["synthetic"] = synthetic
    reports["python"] = platform.python_version()
    reports["ridge_fixed_model"] = validate_fixed_model(
        model, result.train_samples, result.validation_samples
    )
    reports["smoothing"] = compare_smoothing(
        [model.predict_raw(s.features) for s in result.validation_samples],
        result.validation_samples,
        model.screen_width,
        model.screen_height,
    )
    reports["conditions"] = {
        "screen": [model.screen_width, model.screen_height],
        "generator": "src.demo.build_demo_calibration seed=2026" if synthetic else None,
        "camera": "none"
        if synthetic
        else "not recorded by old calibration; consult session hardware log",
        "raw_unclipped": True,
        "temporal_dependence": "frames within a target are correlated",
        "physical_accuracy": "not measured",
    }
    return reports


def _csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            # Neutralize spreadsheet formulas in text fields; retain numeric values.
            writer.writerow(
                {
                    k: (
                        "'" + v
                        if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                        else v
                    )
                    for k, v in row.items()
                }
            )
    if os.name == "posix":
        Path(path).chmod(0o600)


def dataset(storage, synthetic=False, rules=RULES):
    rows = []
    points = []
    sessions = []
    calibrations = {}
    for session in storage.list_sessions():
        if session.is_synthetic != synthetic:
            continue
        sessions.append(asdict(session))
        for record in storage.load_trials(session.session_id):
            rows.append(derive_trial(record, session.participant_id, rules))
            for point in record.gaze_points:
                d = asdict(point)
                d["head_pose"] = json.dumps(d["head_pose"])
                points.append({"trial_id": record.trial_id, **d})
            if record.calibration_id:
                calibrations[record.calibration_id] = record.research_metadata
    return rows, points, sessions, calibrations


def analyze_dataset(storage, synthetic=False, bootstrap=200):
    rules = {
        None: RULES,
        **{
            threshold: replace(RULES, min_temporal_coverage=threshold) for threshold in (0.50, 0.85)
        },
    }
    rows = {threshold: [] for threshold in rules}
    for session in storage.list_sessions():
        if session.is_synthetic != synthetic:
            continue
        for record in storage.load_trials(session.session_id):
            for threshold, quality_rules in rules.items():
                rows[threshold].append(derive_trial(record, session.participant_id, quality_rules))
    report = analyze_choices(rows[None], bootstrap=bootstrap)
    report["sensitivity"] = {
        str(threshold): analyze_choices(rows[threshold], bootstrap=bootstrap)
        for threshold in rules
        if threshold is not None
    }
    report["versions"] = runtime_versions()
    report["protocol_sha256"] = fingerprint(PROTOCOL)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("benchmark-demo", help="Synthetic software check; no webcam evidence")
    demo.add_argument("--output", required=True)
    for name in ("benchmark-db", "export", "analyze"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--db", required=True)
        cmd.add_argument("--output", required=True)
        if name == "benchmark-db":
            cmd.add_argument("--calibration-id", required=True)
        else:
            cmd.add_argument(
                "--synthetic",
                action="store_true",
                help="Select only synthetic sessions (default: only real)",
            )
        if name == "analyze":
            cmd.add_argument("--bootstrap", type=int, default=200)
        if name == "export":
            cmd.add_argument("--parquet", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "benchmark-demo":
        report = benchmark(build_demo_calibration(1440, 900), True)
        write_json(args.output, report)
        print(f"Synthetic benchmark: {args.output}")
        return
    db = Path(args.db)
    if not db.is_file():
        parser.error("Database must already exist")
    if args.command == "analyze" and args.bootstrap < 1:
        parser.error("bootstrap must be positive")
    with Storage(db) as storage:
        if args.command == "benchmark-db":
            from .calibration import CalibrationResult, GazeCalibrationModel

            row = storage._connection.execute(
                "SELECT * FROM calibration_runs WHERE calibration_id=?", (args.calibration_id,)
            ).fetchone()
            if row is None:
                parser.error("Unknown calibration ID")
            model = GazeCalibrationModel.from_json(row["model_json"])
            samples = storage.calibration_samples(args.calibration_id)
            result = CalibrationResult(
                model,
                model.metrics,
                [s for s in samples if s.split == "train"],
                [s for s in samples if s.split == "validation"],
            )
            report = benchmark(result, bool(row["is_synthetic"]))
            report["calibration_id"] = args.calibration_id
            write_json(args.output, report)
            return
        if args.command == "analyze":
            report = analyze_dataset(storage, args.synthetic, args.bootstrap)
            write_json(args.output, report)
            print(report["status"])
            return
        rows, points, sessions, _ = dataset(storage, args.synthetic)
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            out.chmod(0o700)
        _csv(out / "trials.csv", rows)
        _csv(out / "gaze.csv", points)
        _csv(out / "sessions.csv", sessions)
        provenance = {
            row["trial_id"]: json.loads(row["research_metadata_json"] or "{}")
            for row in storage._connection.execute(
                "SELECT t.trial_id, t.research_metadata_json FROM trials t "
                "JOIN sessions s USING(session_id) WHERE s.is_synthetic=?",
                (int(args.synthetic),),
            )
        }
        write_json(
            out / "trial_provenance.json",
            [
                {"trial_id": row["trial_id"], "metadata": provenance[row["trial_id"]]}
                for row in rows
            ],
        )
        write_json(
            out / "calibrations.json",
            [
                dict(row)
                for row in storage._connection.execute(
                    "SELECT c.* FROM calibration_runs c JOIN sessions s USING(session_id) WHERE s.is_synthetic=?",
                    (int(args.synthetic),),
                )
            ],
        )
        write_json(
            out / "validation_runs.json",
            [
                dict(row)
                for row in storage._connection.execute(
                    "SELECT v.* FROM validation_runs v JOIN calibration_runs c USING(calibration_id) "
                    "JOIN sessions s USING(session_id) WHERE s.is_synthetic=?",
                    (int(args.synthetic),),
                )
            ],
        )
        if args.parquet:
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq
            except ImportError:
                parser.error("CSV exported. Parquet requires requirements-research.txt")
            if rows:
                pq.write_table(pa.Table.from_pylist(rows), out / "trials.parquet")
            if points:
                pq.write_table(pa.Table.from_pylist(points), out / "gaze.parquet")
        files = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in out.iterdir()
            if p.is_file() and p.name != "manifest.json"
        }
        write_json(
            out / "manifest.json",
            {
                "protocol": PROTOCOL,
                "protocol_sha256": fingerprint(PROTOCOL),
                "synthetic": args.synthetic,
                "versions": runtime_versions(),
                "files_sha256": files,
            },
        )


if __name__ == "__main__":
    main()
