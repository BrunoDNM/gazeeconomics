"""Causal filters and replay diagnostics; no claim that smoothing improves accuracy."""

from __future__ import annotations

import numpy as np

from .calibration import GazeSmoother


class ExponentialFilter:
    def __init__(self, tau=0.10):
        self.tau = tau
        self.reset()

    def reset(self):
        self.value = None
        self.t = None

    def update(self, x, y, t):
        z = np.asarray([x, y], dtype=float)
        if self.t is None or not 0 < t - self.t <= 0.35:
            self.value = z
        else:
            alpha = 1 - np.exp(-(t - self.t) / self.tau)
            self.value = alpha * z + (1 - alpha) * self.value
        self.t = t
        return tuple(self.value)


class KalmanFilter:
    """Constant velocity per axis; units are normalized screen coordinates."""

    def __init__(self, measurement_variance=0.001, acceleration_variance=1.0):
        self.r = measurement_variance
        self.q = acceleration_variance
        self.reset()

    def reset(self):
        self.state = None
        self.t = None
        self.p = np.eye(2)

    def update(self, x, y, t):
        z = np.asarray([x, y], dtype=float)
        if self.t is None or not 0 < t - self.t <= 0.35:
            self.state = np.column_stack((z, np.zeros(2)))
            self.p = np.eye(2)
        else:
            dt = t - self.t
            f = np.array([[1, dt], [0, 1]])
            q = self.q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
            self.state = self.state @ f.T
            self.p = f @ self.p @ f.T + q
            k = self.p[:, 0] / (self.p[0, 0] + self.r)
            self.state += (z - self.state[:, 0])[:, None] * k
            self.p = (np.eye(2) - np.outer(k, [1, 0])) @ self.p
        self.t = t
        return tuple(self.state[:, 0])


def compare_smoothing(predictions, samples, width, height):
    """Reset at each target/gap. Spatial errors use raw predictions as baseline."""
    factories = {
        "raw": None,
        "exponential_tau_100ms": ExponentialFilter,
        "kalman": KalmanFilter,
        "one_euro": GazeSmoother,
    }
    reports = {}
    targets = np.asarray([(s.target_x, s.target_y) for s in samples])
    groups = [(s.target_x, s.target_y) for s in samples]
    for name, factory in factories.items():
        filt = factory() if factory else None
        out = []
        for i, (p, s) in enumerate(zip(predictions, samples)):
            if filt and (i == 0 or groups[i] != groups[i - 1]):
                filt.reset()
            out.append(filt.update(*p, s.timestamp) if filt else p)
        out = np.asarray(out)
        errors = np.linalg.norm((out - targets) * [width, height], axis=1)
        spreads = []
        for g in set(groups):
            idx = [i for i, k in enumerate(groups) if k == g]
            residual = (out[idx] - out[idx].mean(axis=0)) * [width, height]
            spreads.extend(np.sum(residual**2, axis=1))
        probe = factory() if factory else None
        response = []
        for i in range(120):
            z = 0.2 if i < 30 else 0.8
            response.append((probe.update(z, z, i / 30) if probe else (z, z))[0])
        crossings = [i for i in range(30, 120) if response[i] >= 0.74]
        reports[name] = {
            "mean_error_px": float(errors.mean()),
            "median_error_px": float(np.median(errors)),
            "stationary_jitter_rms_px": float(np.sqrt(np.mean(spreads))),
            "synthetic_step_90pct_lag_s": (crossings[0] - 30) / 30 if crossings else None,
        }
    return {
        "filters": reports,
        "lag_conditions": "noise-free .2 to .8 step at 30 Hz; algorithmic delay only",
        "warning": "Replay target jitter is precision; spatial error is accuracy. Camera/display latency unmeasured.",
    }
