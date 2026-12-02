# Rust → OCaml audit and migration plan

Audit completed 2026-11-07 before application changes. No Git metadata is present.
See `reports/migration/audit-inventory.txt` and `original-sha256.json` for the
application/research artifact inventory and original source/data hashes.
Virtual environments and generated caches are not first-party sources.

## Existing components and contracts

There are **no first-party Rust sources, Cargo manifests, PyO3/maturin bindings,
Rust executables or Rust build dependencies**. OpenCV, MediaPipe, PySide6, NumPy
and sklearn remain installed Python dependencies, including their native wheels.
`src/camera.py`, `eye_tracker.py`, `calibration.py`, `filtering.py` and the UI
tracking worker own frame capture, monotonic timing, gaze estimation, Ridge
calibration and smoothing. They are latency-critical Python/CV components.
`analysis.py`, `statistics.py`, `validation.py` and `research_cli.py` own offline
research. None calls Rust or another local process.

`src/storage.py` owns the versioned SQLite schema, session/calibration/trial/gaze
records and JSON models. `models.py` preserves coordinates, frame offsets and
processing/delivery latencies. CSV/JSON and optional Parquet exports are public
contracts. PySide6 is the existing frontend. No PHP, Java, MySQL, Docker or CI
configuration exists in this project. Requirements and README are its setup
contract; tests use an offscreen Qt platform.

## Replacement decision and risks

No OCaml replacement is required. Preserve Python CV, model fitting, filtering,
timestamps, event order, data schema, calibration JSON, seeds and statistics.
Adding IPC or migrating a Python component would violate the requested scope.
Do not add an OCaml toolchain dependency to this Python-only application.

## Verification and performance

Baseline: **68 tests passed**, including calibration/model validation, filtering,
timestamps, storage, experiment statistics and offscreen UI. Re-run unchanged
tests and original-source hash checks. The existing `benchmark-demo` command was
executed to a separate migration artifact, preserving the original report. Run
it again and compare deterministic outputs exactly; timing fields vary naturally
and must be excluded from numerical comparisons. No Rust/OCaml timing comparison
is applicable. Webcam capture, physical display timing, human calibration
accuracy and camera end-to-end latency require hardware/participant validation;
synthetic tests cannot establish them. Do not change those reproducibility
boundaries or claim a new scientific validation.
