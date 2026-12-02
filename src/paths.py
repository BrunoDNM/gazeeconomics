"""Local application paths.

GazeEconomics stores everything locally.  The data directory can be overridden
with ``GAZEEX_DATA_DIR`` (used by the test-suite and useful for portable runs).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "GazeEconomics"
APP_VERSION = "0.2.0"
FACE_MODEL_FILENAME = "face_landmarker.task"


def data_dir() -> Path:
    override = os.environ.get("GAZEEX_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / APP_NAME
    return Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / APP_NAME


def database_path() -> Path:
    return data_dir() / "gazeeconomics.sqlite3"


def face_model_path() -> Path:
    override = os.environ.get("GAZEEX_FACE_MODEL")
    if override:
        return Path(override).expanduser().resolve()
    return data_dir() / "models" / FACE_MODEL_FILENAME


def ensure_data_dir() -> Path:
    directory = data_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory
