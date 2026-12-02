# GazeEconomics

GazeEconomics is a desktop prototype for studying where people look while choosing between hypothetical monetary lotteries. The app calibrates the webcam estimate for each session and records choices and gaze estimates locally. The mouse-driven demo lets you try the workflow without using a camera.

## What the software benchmark found

- On artificial calibration data, Ridge regression had the lowest validation error of the three methods compared. Its mean error on four held-out screen targets was **36.72 logical pixels**.
- On a synthetic replay, exponential smoothing reduced mean error to **24.68 pixels** and delayed the response to a synthetic step change by **200 milliseconds**.

The input generator has a nearly linear relationship with the target. These tests used no participants or webcam and cannot establish physical tracking accuracy or an association between gaze and choices.

## Run the demo

Use Python 3.11+ with MediaPipe and Qt wheels for your platform. The reference environment uses Python 3.12. The pinned MediaPipe range could not be installed on the Linux ARM64 validation host.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --demo
```

See the [technical guide](TECHNICAL.md), [results](RESULTS.md), [limitations](LIMITATIONS.md), and [ethics notes](ETHICS.md).

The project code is available under the [MIT License](LICENSE).
