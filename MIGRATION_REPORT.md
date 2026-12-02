# Rust → OCaml migration report — 2026-11-07

## Outcome and changes

The complete first-party audit found **no Rust component to migrate**. Python
OpenCV/MediaPipe capture and gaze estimation, calibration models, filtering,
timestamps, experiment logging, statistical analysis, PySide6 UI and SQLite
storage remain unchanged. Third-party native wheels remain installed. No OCaml
runtime, IPC, network service or additional frame-processing step was added.

Added the audit/migration plan, this report, migration evidence and a repeatable
original-file integrity check; updated the README. No application code,
dependencies, model serialization, schema, tests or calibration/data formats
were changed. No Rust removal or Rust/OCaml differential test is applicable.

## Executed verification

- **68 existing tests passed before and after the audit**, including calibration,
  gaze validation, filtering, monotonic sample timestamps, storage, analysis,
  research protocol and offscreen Qt UI.
- `scripts/verify_migration.py` confirmed **36 original Python source/test files
  byte-for-byte unchanged**. There were no user experiment datasets in this
  project tree to transform.
- Executed the existing synthetic `benchmark-demo` before/after into separate
  artifacts: **198 training rows and 56 test rows**. All deterministic JSON
  model/calibration/filter/statistical outputs matched exactly. Only
  `models.*.batch_prediction_ms_per_row` was excluded from exact comparison:
  these three measured timings naturally vary. No numerical tolerance was needed
  for the remaining outputs in this same environment.

| Python model | Before, ms/row | After, ms/row |
|---|---:|---:|
| Ridge | 0.00243527 | 0.00250595 |
| Polynomial Ridge | 0.00537500 | 0.00537798 |
| Random forest | 0.04681546 | 0.04799777 |

These are individual synthetic batch measurements, not distributions, migration
speedups or physical camera latency. No model/filter implementation changed.
Evidence: `reports/migration/baseline-tests.txt`, `post-tests.txt`,
`baseline-synthetic-benchmark.json`, `post-synthetic-benchmark.json`,
`synthetic-equivalence.json`, `integrity.json` and the audit/hash manifests.
The original research reports were preserved.

## Integration, equivalence and limitations

No language boundary changed. Frame timestamps, coordinates, calibration JSON,
event order and experimental records retain their existing Python interfaces;
tests exercise timing/order validation and storage round trips. Scientific
models, seeds, tolerances and statistical methods remain unchanged.

Validation used macOS arm64, CPython 3.12.14 and Qt's offscreen platform. No live
webcam, participant calibration, physical display synchronization or end-to-end
camera latency distribution was measured. Synthetic equivalence does not establish
human eye-tracking accuracy or causal economic conclusions. Optional Parquet
export and other operating systems were not newly validated. There is no
unresolved Rust migration issue because no first-party Rust was present.

Reproduce from the project root:

```sh
.venv/bin/python scripts/verify_migration.py
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
.venv/bin/python -m src.research_cli benchmark-demo --output /tmp/gaze-recheck.json
```
