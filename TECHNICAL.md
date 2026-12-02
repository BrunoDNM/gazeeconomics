# Pilot instrument and verification

The [methodology](METHODOLOGY.md) and [experiment protocol](EXPERIMENT_PROTOCOL.md) describe webcam features, nine calibration targets, four separate test targets, 12 fixed-model validation targets and a randomized 12-choice block. MediaPipe produces landmark features. Ridge, regularized polynomial Ridge and random forest are benchmarked with target-grouped cross-validation. The software records the quality of estimates, including out-of-screen extrapolations, and distinguishes raw estimates from smoothed versions. [Data dictionary](DATA_DICTIONARY.md) · [Ethics and local data handling](ETHICS.md)

The [saved synthetic benchmark](reports/synthetic_benchmark.json) uses seed 2026, 198 training samples, 56 test samples and a 1440 × 900 logical-pixel screen. Mean spatial error was 36.72 px for Ridge, 48.51 px for polynomial Ridge and 153.93 px for random forest on this generator. One Euro and exponential smoothing improved the stationary replay but delayed step responses. Pixel values are logical Qt units. Software timestamps and artificial 30 Hz replay do not measure display or webcam latency. Correlated frames on a few targets cannot support population uncertainty estimates. [Results](RESULTS.md) · [Limitations](LIMITATIONS.md)

## Run the software checks

```sh
python -m pip install -r requirements-dev.txt
QT_QPA_PLATFORM=offscreen python -m pytest -q
python -m ruff check src tests scripts main.py
python -m ruff format --check src tests scripts main.py
python -m src.research_cli benchmark-demo --output /tmp/gaze-synthetic-benchmark.json
```

Run `python main.py` to use the webcam with the local consent screen. The app can download the official [Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task). For offline use, point `GAZEEX_FACE_MODEL` to that file. Define `GAZEEX_DATA_DIR` for local SQLite/JSON and `GAZEEX_CAMERA_INDEX` to choose a camera. The layout and CLI for validating a fixed model, exporting and analyzing a local study are in the methodology and `python -m src.research_cli --help`. Parquet export uses the optional research requirements.

The release includes synthetic reference outputs. No session databases, participant exports, videos or downloaded model binaries are included. Webcam accuracy, tests with consenting people and behavioral effects remain unmeasured. The project code is available under the [MIT License](LICENSE).
