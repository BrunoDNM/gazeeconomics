"""Local SQLite persistence for sessions, calibration and experimental data."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from .analysis import TrialMetrics
from .calibration import CalibrationResult, CalibrationSample, GazeCalibrationModel
from .experiment import Alternative, Trial, TrialRecord
from .models import GazePoint
from .paths import APP_VERSION, database_path


class StorageError(RuntimeError):
    pass


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class SessionInfo:
    session_id: str
    participant_id: str
    started_at: str
    ended_at: str | None
    is_synthetic: bool
    app_version: str
    screen_width: int
    screen_height: int
    trial_count: int = 0
    has_calibration: bool = False


@dataclass
class StoredCalibration:
    calibration_id: str
    session_id: str
    created_at: str
    is_synthetic: bool
    active: bool
    model: GazeCalibrationModel
    train_count: int
    validation_count: int
    validation_kind: str

    @property
    def metrics(self):
        return self.model.metrics

    @property
    def screen_size(self) -> tuple[int, int]:
        return self.model.screen_width, self.model.screen_height


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    participant_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    is_synthetic INTEGER NOT NULL DEFAULT 0,
    app_version TEXT NOT NULL,
    screen_width INTEGER NOT NULL,
    screen_height INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS calibration_runs (
    calibration_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    is_synthetic INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 0,
    alpha REAL NOT NULL,
    train_count INTEGER NOT NULL,
    validation_count INTEGER NOT NULL,
    validation_kind TEXT NOT NULL,
    validation_mae_px REAL,
    validation_median_px REAL,
    validation_p90_px REAL,
    validation_diag_fraction REAL,
    validation_label TEXT,
    screen_width INTEGER NOT NULL,
    screen_height INTEGER NOT NULL,
    model_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS calibration_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    calibration_id TEXT NOT NULL REFERENCES calibration_runs(calibration_id) ON DELETE CASCADE,
    split TEXT NOT NULL,
    point_index INTEGER NOT NULL,
    target_x REAL NOT NULL,
    target_y REAL NOT NULL,
    features_json TEXT NOT NULL,
    quality REAL NOT NULL,
    predicted_x REAL,
    predicted_y REAL,
    timestamp REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS trials (
    trial_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    trial_index INTEGER NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    left_kind TEXT NOT NULL,
    right_kind TEXT NOT NULL,
    safe_amount REAL NOT NULL,
    risky_amount REAL NOT NULL,
    risky_probability REAL NOT NULL,
    safe_on_left INTEGER NOT NULL,
    chosen_kind TEXT,
    chosen_side TEXT,
    decision_time_s REAL,
    status TEXT NOT NULL,
    left_rect_json TEXT NOT NULL,
    right_rect_json TEXT NOT NULL,
    left_dwell_s REAL NOT NULL,
    right_dwell_s REAL NOT NULL,
    center_dwell_s REAL NOT NULL,
    total_dwell_s REAL NOT NULL,
    left_fixations INTEGER NOT NULL,
    right_fixations INTEGER NOT NULL,
    center_fixations INTEGER NOT NULL,
    total_fixations INTEGER NOT NULL,
    sample_count INTEGER NOT NULL,
    valid_gaze_samples INTEGER NOT NULL,
    usable_samples INTEGER NOT NULL,
    high_quality_samples INTEGER NOT NULL,
    face_missing_samples INTEGER NOT NULL,
    usable_quality_ratio REAL NOT NULL,
    high_quality_ratio REAL NOT NULL,
    mean_quality REAL NOT NULL,
    dominant_region TEXT NOT NULL,
    quality_label TEXT NOT NULL,
    notes_json TEXT NOT NULL,
    is_synthetic INTEGER NOT NULL,
    UNIQUE(session_id, trial_index)
);

CREATE TABLE IF NOT EXISTS gaze_points (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id TEXT NOT NULL REFERENCES trials(trial_id) ON DELETE CASCADE,
    t_offset_s REAL NOT NULL,
    x REAL,
    y REAL,
    quality REAL NOT NULL,
    region TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS validation_runs (
    validation_id TEXT PRIMARY KEY,
    calibration_id TEXT NOT NULL REFERENCES calibration_runs(calibration_id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    report_json TEXT NOT NULL,
    samples_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trials_session ON trials(session_id);
CREATE INDEX IF NOT EXISTS idx_gaze_points_trial ON gaze_points(trial_id);
CREATE INDEX IF NOT EXISTS idx_calibration_session ON calibration_runs(session_id);
"""


class Storage:
    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else database_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        if not self.db_path.exists():
            fd = os.open(self.db_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
        if os.name == "posix":
            self.db_path.chmod(0o600)
        self._connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 5000")
        self._connection.execute("PRAGMA secure_delete = ON")
        version = self._connection.execute("PRAGMA user_version").fetchone()[0]
        if version > 2:
            self._connection.close()
            raise StorageError("Banco de dados criado por uma versão mais nova do aplicativo.")
        self._connection.executescript(_SCHEMA)
        if version < 2:
            with self._connection:
                additions = {
                    "sessions": {"consent_json": "TEXT"},
                    "trials": {
                        "calibration_id": "TEXT REFERENCES calibration_runs(calibration_id)",
                        "research_metadata_json": "TEXT",
                        "duration_s": "REAL",
                    },
                    "gaze_points": {
                        "raw_x": "REAL",
                        "raw_y": "REAL",
                        "processing_latency_s": "REAL",
                        "delivery_latency_s": "REAL",
                        "head_pose_json": "TEXT",
                        "invalid_reason": "TEXT",
                    },
                }
                for table, columns in additions.items():
                    existing = {
                        r[1] for r in self._connection.execute(f"PRAGMA table_info({table})")
                    }
                    for column, declaration in columns.items():
                        if column not in existing:
                            self._connection.execute(
                                f"ALTER TABLE {table} ADD COLUMN {column} {declaration}"
                            )
                self._connection.execute("PRAGMA user_version = 2")
        self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ sessions

    def create_session(
        self,
        participant_id: str,
        *,
        is_synthetic: bool,
        screen_width: int,
        screen_height: int,
        app_version: str = APP_VERSION,
    ) -> SessionInfo:
        if screen_width <= 0 or screen_height <= 0:
            raise ValueError("Dimensões de tela inválidas.")
        participant = " ".join(str(participant_id).split())
        if not participant:
            raise ValueError("Identificador do participante é obrigatório.")
        if len(participant) > 64:
            raise ValueError("Identificador do participante deve ter no máximo 64 caracteres.")
        session_id = "ses_" + uuid.uuid4().hex
        started_at = _utc_now_iso()
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO sessions(session_id, participant_id, started_at, is_synthetic, "
                "app_version, screen_width, screen_height) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    participant,
                    started_at,
                    int(is_synthetic),
                    app_version,
                    int(screen_width),
                    int(screen_height),
                ),
            )
        return SessionInfo(
            session_id=session_id,
            participant_id=participant,
            started_at=started_at,
            ended_at=None,
            is_synthetic=is_synthetic,
            app_version=app_version,
            screen_width=int(screen_width),
            screen_height=int(screen_height),
        )

    def record_consent(self, session_id: str, *, version: str = "local-pilot-1") -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE sessions SET consent_json=? WHERE session_id=?",
                (
                    json.dumps(
                        {
                            "version": version,
                            "accepted_at": _utc_now_iso(),
                            "scope": "local pilot; not institutional ethics approval",
                        }
                    ),
                    session_id,
                ),
            )

    def end_session(self, session_id: str) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE sessions SET ended_at = COALESCE(ended_at, ?) WHERE session_id = ?",
                (_utc_now_iso(), session_id),
            )

    def get_session(self, session_id: str) -> SessionInfo | None:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM trials t WHERE t.session_id = s.session_id) AS trial_count,
                       EXISTS(SELECT 1 FROM calibration_runs c
                              WHERE c.session_id = s.session_id AND c.active = 1) AS has_calibration
                FROM sessions s WHERE s.session_id = ?
                """,
                (session_id,),
            ).fetchone()
        return self._session_from_row(row) if row else None

    def list_sessions(self) -> list[SessionInfo]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM trials t WHERE t.session_id = s.session_id) AS trial_count,
                       EXISTS(SELECT 1 FROM calibration_runs c
                              WHERE c.session_id = s.session_id AND c.active = 1) AS has_calibration
                FROM sessions s ORDER BY s.started_at DESC
                """
            ).fetchall()
        return [self._session_from_row(row) for row in rows]

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            with self._connection:
                cursor = self._connection.execute(
                    "DELETE FROM sessions WHERE session_id = ?", (session_id,)
                )
                deleted = cursor.rowcount > 0
            if deleted:
                self._vacuum()
        return deleted

    def delete_all_sessions(self) -> int:
        with self._lock:
            with self._connection:
                cursor = self._connection.execute("DELETE FROM sessions")
                deleted = cursor.rowcount
            self._vacuum()
        return deleted

    def _vacuum(self) -> None:
        """Reclaim free pages so deleted session data is not left in the file."""

        try:
            self._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._connection.execute("VACUUM")
        except sqlite3.DatabaseError:
            pass

    @staticmethod
    def _session_from_row(row: sqlite3.Row) -> SessionInfo:
        keys = row.keys()
        return SessionInfo(
            session_id=row["session_id"],
            participant_id=row["participant_id"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            is_synthetic=bool(row["is_synthetic"]),
            app_version=row["app_version"],
            screen_width=int(row["screen_width"]),
            screen_height=int(row["screen_height"]),
            trial_count=int(row["trial_count"]) if "trial_count" in keys else 0,
            has_calibration=bool(row["has_calibration"]) if "has_calibration" in keys else False,
        )

    # -------------------------------------------------------------- calibration

    def save_calibration(
        self, session_id: str, result: CalibrationResult, *, is_synthetic: bool | None = None
    ) -> str:
        session = self.get_session(session_id)
        if session is None:
            raise StorageError("Sessão não encontrada.")
        synthetic = session.is_synthetic if is_synthetic is None else bool(is_synthetic)
        if synthetic != session.is_synthetic:
            raise StorageError("Dados sintéticos não podem ser misturados com uma sessão real.")
        metrics = result.model.metrics
        calibration_id = "cal_" + uuid.uuid4().hex
        created_at = _utc_now_iso()
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE calibration_runs SET active = 0 WHERE session_id = ?", (session_id,)
            )
            self._connection.execute(
                """
                INSERT INTO calibration_runs(
                    calibration_id, session_id, created_at, is_synthetic, active, alpha,
                    train_count, validation_count, validation_kind,
                    validation_mae_px, validation_median_px, validation_p90_px,
                    validation_diag_fraction, validation_label,
                    screen_width, screen_height, model_json
                ) VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    calibration_id,
                    session_id,
                    created_at,
                    int(synthetic),
                    float(result.model.alpha),
                    int(result.train_count),
                    int(result.validation_count),
                    metrics.kind if metrics else "none",
                    metrics.mae_px if metrics else None,
                    metrics.median_px if metrics else None,
                    metrics.p90_px if metrics else None,
                    metrics.diag_fraction if metrics else None,
                    metrics.label if metrics else None,
                    int(result.model.screen_width),
                    int(result.model.screen_height),
                    result.model.to_json(),
                ),
            )
            rows = []
            for sample in result.train_samples:
                rows.append(
                    (
                        calibration_id,
                        "train",
                        int(sample.point_index),
                        float(sample.target_x),
                        float(sample.target_y),
                        json.dumps([float(v) for v in sample.features]),
                        float(sample.quality),
                        sample.predicted_x,
                        sample.predicted_y,
                        float(sample.timestamp),
                    )
                )
            for sample in result.validation_samples:
                rows.append(
                    (
                        calibration_id,
                        "validation",
                        int(sample.point_index),
                        float(sample.target_x),
                        float(sample.target_y),
                        json.dumps([float(v) for v in sample.features]),
                        float(sample.quality),
                        sample.predicted_x,
                        sample.predicted_y,
                        float(sample.timestamp),
                    )
                )
            if rows:
                self._connection.executemany(
                    """
                    INSERT INTO calibration_samples(
                        calibration_id, split, point_index, target_x, target_y,
                        features_json, quality, predicted_x, predicted_y, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        return calibration_id

    def save_validation(self, calibration_id: str, samples, report: dict) -> str:
        validation_id = "val_" + uuid.uuid4().hex
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO validation_runs VALUES (?, ?, ?, ?, ?)",
                (
                    validation_id,
                    calibration_id,
                    _utc_now_iso(),
                    json.dumps(report, allow_nan=False),
                    json.dumps([asdict(s) for s in samples], allow_nan=False),
                ),
            )
        return validation_id

    def latest_validation(self, calibration_id: str):
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM validation_runs WHERE calibration_id=? ORDER BY rowid DESC LIMIT 1",
                (calibration_id,),
            ).fetchone()
        if row is None:
            return None
        samples = []
        for data in json.loads(row["samples_json"]):
            data["features"] = tuple(data["features"])
            samples.append(CalibrationSample(**data))
        return row["validation_id"], samples, json.loads(row["report_json"])

    def calibration_samples(self, calibration_id: str) -> list[CalibrationSample]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM calibration_samples WHERE calibration_id=? ORDER BY id",
                (calibration_id,),
            ).fetchall()
        return [
            CalibrationSample(
                tuple(json.loads(r["features_json"])),
                r["target_x"],
                r["target_y"],
                r["quality"],
                r["point_index"],
                r["timestamp"],
                r["split"],
                r["predicted_x"],
                r["predicted_y"],
            )
            for r in rows
        ]

    def get_active_calibration(self, session_id: str) -> StoredCalibration | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM calibration_runs WHERE session_id = ? AND active = 1 "
                "ORDER BY created_at DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            model = GazeCalibrationModel.from_json(row["model_json"])
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise StorageError("Modelo de calibração armazenado está corrompido.") from exc
        return StoredCalibration(
            calibration_id=row["calibration_id"],
            session_id=row["session_id"],
            created_at=row["created_at"],
            is_synthetic=bool(row["is_synthetic"]),
            active=bool(row["active"]),
            model=model,
            train_count=int(row["train_count"]),
            validation_count=int(row["validation_count"]),
            validation_kind=row["validation_kind"],
        )

    # -------------------------------------------------------------------- trials

    def save_trial(self, record: TrialRecord) -> None:
        session = self.get_session(record.session_id)
        if session is None:
            raise StorageError("Sessão da tentativa não encontrada.")
        if bool(record.is_synthetic) != session.is_synthetic:
            raise StorageError("Tentativa sintética não pode ser mesclada a uma sessão real.")
        if record.calibration_id is not None:
            row = self._connection.execute(
                "SELECT session_id FROM calibration_runs WHERE calibration_id = ?",
                (record.calibration_id,),
            ).fetchone()
            if row is None or row[0] != record.session_id:
                raise StorageError("Calibração não pertence à sessão.")
        for i, point in enumerate(record.gaze_points):
            if (
                not math.isfinite(point.t_offset)
                or point.t_offset < 0
                or not math.isfinite(point.quality)
                or not 0 <= point.quality <= 1
                or (i and point.t_offset <= record.gaze_points[i - 1].t_offset)
                or (record.duration_s is not None and point.t_offset > record.duration_s)
            ):
                raise StorageError("Tempo/qualidade de amostra inválidos.")
            if (point.x is None) != (point.y is None):
                raise StorageError("Par de coordenadas incompleto.")
            for coordinate in (point.x, point.y):
                if coordinate is not None and (
                    not math.isfinite(coordinate) or not 0 <= coordinate <= 1
                ):
                    raise StorageError("Coordenada fora da tela ou não finita.")
            for value in (
                point.raw_x,
                point.raw_y,
                point.processing_latency_s,
                point.delivery_latency_s,
            ):
                if value is not None and not math.isfinite(value):
                    raise StorageError("Valor derivado não finito.")
        metrics = record.metrics
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO trials(
                    trial_id, session_id, trial_index, started_at, ended_at,
                    left_kind, right_kind, safe_amount, risky_amount, risky_probability,
                    safe_on_left, chosen_kind, chosen_side, decision_time_s, status,
                    left_rect_json, right_rect_json,
                    left_dwell_s, right_dwell_s, center_dwell_s, total_dwell_s,
                    left_fixations, right_fixations, center_fixations, total_fixations,
                    sample_count, valid_gaze_samples, usable_samples, high_quality_samples,
                    face_missing_samples, usable_quality_ratio, high_quality_ratio,
                    mean_quality, dominant_region, quality_label, notes_json, is_synthetic
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.trial_id,
                    record.session_id,
                    record.trial.index,
                    record.started_at,
                    record.ended_at,
                    record.trial.left.kind,
                    record.trial.right.kind,
                    record.trial.safe.amount,
                    record.trial.risky.amount,
                    record.trial.risky.probability,
                    int(record.trial.safe_on_left),
                    record.chosen_kind,
                    record.chosen_side,
                    record.decision_time_s,
                    record.status,
                    json.dumps(list(record.left_rect)),
                    json.dumps(list(record.right_rect)),
                    metrics.left_dwell_s,
                    metrics.right_dwell_s,
                    metrics.center_dwell_s,
                    metrics.total_dwell_s,
                    metrics.left_fixations,
                    metrics.right_fixations,
                    metrics.center_fixations,
                    metrics.total_fixations,
                    metrics.sample_count,
                    metrics.valid_gaze_samples,
                    metrics.usable_samples,
                    metrics.high_quality_samples,
                    metrics.face_missing_samples,
                    metrics.usable_quality_ratio,
                    metrics.high_quality_ratio,
                    metrics.mean_quality,
                    metrics.dominant_region,
                    metrics.quality_label,
                    json.dumps(list(metrics.notes), ensure_ascii=False),
                    int(record.is_synthetic),
                ),
            )
            self._connection.execute(
                "UPDATE trials SET calibration_id=?, research_metadata_json=?, duration_s=? WHERE trial_id=?",
                (
                    record.calibration_id,
                    json.dumps(record.research_metadata, allow_nan=False),
                    record.duration_s,
                    record.trial_id,
                ),
            )
            if record.gaze_points:
                self._connection.executemany(
                    "INSERT INTO gaze_points(trial_id, t_offset_s, x, y, quality, region, raw_x, raw_y, "
                    "processing_latency_s, delivery_latency_s, head_pose_json, invalid_reason) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            record.trial_id,
                            point.t_offset,
                            point.x,
                            point.y,
                            point.quality,
                            point.region,
                            point.raw_x,
                            point.raw_y,
                            point.processing_latency_s,
                            point.delivery_latency_s,
                            json.dumps(point.head_pose) if point.head_pose is not None else None,
                            point.invalid_reason,
                        )
                        for point in record.gaze_points
                    ],
                )

    def load_trials(self, session_id: str) -> list[TrialRecord]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM trials WHERE session_id = ? ORDER BY trial_index",
                (session_id,),
            ).fetchall()
            gaze_rows = self._connection.execute(
                """
                SELECT g.* FROM gaze_points g
                JOIN trials t ON t.trial_id = g.trial_id
                WHERE t.session_id = ? ORDER BY g.trial_id, g.t_offset_s
                """,
                (session_id,),
            ).fetchall()
        by_trial: dict[str, list[GazePoint]] = {}
        for row in gaze_rows:
            by_trial.setdefault(row["trial_id"], []).append(
                GazePoint(
                    t_offset=float(row["t_offset_s"]),
                    x=row["x"],
                    y=row["y"],
                    quality=float(row["quality"]),
                    region=row["region"],
                    raw_x=row["raw_x"],
                    raw_y=row["raw_y"],
                    processing_latency_s=row["processing_latency_s"],
                    delivery_latency_s=row["delivery_latency_s"],
                    head_pose=tuple(json.loads(row["head_pose_json"]))
                    if row["head_pose_json"]
                    else None,
                    invalid_reason=row["invalid_reason"],
                )
            )
        records = []
        for row in rows:
            safe = Alternative("safe", float(row["safe_amount"]), 1.0)
            risky = Alternative(
                "risky", float(row["risky_amount"]), float(row["risky_probability"])
            )
            trial = Trial(
                index=int(row["trial_index"]),
                safe=safe,
                risky=risky,
                safe_on_left=bool(row["safe_on_left"]),
                trial_uid=row["trial_id"],
            )
            metrics = TrialMetrics(
                left_dwell_s=float(row["left_dwell_s"]),
                right_dwell_s=float(row["right_dwell_s"]),
                center_dwell_s=float(row["center_dwell_s"]),
                total_dwell_s=float(row["total_dwell_s"]),
                left_fixations=int(row["left_fixations"]),
                right_fixations=int(row["right_fixations"]),
                center_fixations=int(row["center_fixations"]),
                total_fixations=int(row["total_fixations"]),
                sample_count=int(row["sample_count"]),
                valid_gaze_samples=int(row["valid_gaze_samples"]),
                usable_samples=int(row["usable_samples"]),
                high_quality_samples=int(row["high_quality_samples"]),
                face_missing_samples=int(row["face_missing_samples"]),
                usable_quality_ratio=float(row["usable_quality_ratio"]),
                high_quality_ratio=float(row["high_quality_ratio"]),
                mean_quality=float(row["mean_quality"]),
                dominant_region=row["dominant_region"],
                quality_label=row["quality_label"],
                notes=tuple(json.loads(row["notes_json"] or "[]")),
            )
            records.append(
                TrialRecord(
                    session_id=row["session_id"],
                    trial=trial,
                    started_at=row["started_at"],
                    ended_at=row["ended_at"],
                    chosen_kind=row["chosen_kind"],
                    chosen_side=row["chosen_side"],
                    decision_time_s=row["decision_time_s"],
                    status=row["status"],
                    metrics=metrics,
                    gaze_points=by_trial.get(row["trial_id"], []),
                    left_rect=tuple(json.loads(row["left_rect_json"])),  # type: ignore[arg-type]
                    right_rect=tuple(json.loads(row["right_rect_json"])),  # type: ignore[arg-type]
                    is_synthetic=bool(row["is_synthetic"]),
                    calibration_id=row["calibration_id"],
                    research_metadata=json.loads(row["research_metadata_json"] or "{}"),
                    duration_s=row["duration_s"],
                )
            )
        return records

    # ------------------------------------------------------------------ metadata

    def storage_stats(self) -> dict[str, int]:
        with self._lock:
            sessions = self._connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            trials = self._connection.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
            gaze = self._connection.execute("SELECT COUNT(*) FROM gaze_points").fetchone()[0]
            calibrations = self._connection.execute(
                "SELECT COUNT(*) FROM calibration_runs"
            ).fetchone()[0]
        return {
            "sessions": int(sessions),
            "trials": int(trials),
            "gaze_points": int(gaze),
            "calibrations": int(calibrations),
        }

    def calibration_sample_count(self, calibration_id: str) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) FROM calibration_samples WHERE calibration_id = ?",
                (calibration_id,),
            ).fetchone()
        return int(row[0])
