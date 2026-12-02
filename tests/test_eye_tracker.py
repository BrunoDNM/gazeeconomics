import cv2
import numpy as np
import pytest

from src.eye_tracker import (
    _CANONICAL_FACE,
    _POSE_INDICES,
    EyeTracker,
    FeatureExtractionError,
    TrackingBackendError,
    _head_pose,
    _projected_eye_geometry,
    ensure_face_model,
    extract_features,
)


def landmarks():
    points = np.tile([0.5, 0.5, 0.0], (478, 1))
    for ids, x in [((33, 133, 159, 145, 468), 0.25), ((263, 362, 386, 374, 473), 0.65)]:
        for idx, xy in zip(
            ids, [(x, 0.4), (x + 0.1, 0.4), (x + 0.05, 0.38), (x + 0.05, 0.42), (x + 0.05, 0.4)]
        ):
            points[idx, :2] = xy
    points[1, :2] = (0.5, 0.55)
    return points


def test_iris_features_invariant_to_translation_and_scale():
    points = landmarks()
    ids = (33, 133, 159, 145, 468)
    original = _projected_eye_geometry(points, *ids, 640, 480)
    transformed = points.copy()
    transformed[:, :2] = transformed[:, :2] * 0.8 + 0.05
    assert _projected_eye_geometry(transformed, *ids, 640, 480)[:3] == pytest.approx(original[:3])
    assert original[:2] == pytest.approx((0.5, 0.5))
    assert len(extract_features(points, 640, 480).features) == 17


@pytest.mark.parametrize("bad", [np.zeros((100, 3)), np.zeros((478, 2)), np.full((478, 3), np.nan)])
def test_invalid_landmarks(bad):
    with pytest.raises(FeatureExtractionError):
        extract_features(bad, 640, 480)


def test_head_pose_axes_with_known_projection():
    camera = np.array([[576.0, 0, 320.0], [0, 576.0, 240.0], [0, 0, 1.0]])
    image, _ = cv2.projectPoints(
        _CANONICAL_FACE, np.zeros(3), np.array([0.0, 0.0, 500.0]), camera, np.zeros(4)
    )
    points = landmarks()
    for idx, xy in zip(_POSE_INDICES, image.reshape(-1, 2)):
        points[idx, :2] = xy / [640, 480]
    assert _head_pose(points, 640, 480) == pytest.approx((0.0, 0.0, 0.0), abs=1e-4)


def test_no_face_yields_no_gaze_and_releases_detector():
    class Detector:
        closed = False

        def detect(self, frame, timestamp):
            return None

        def close(self):
            self.closed = True

    detector = Detector()
    tracker = EyeTracker(detector=detector)
    assert tracker.process(np.zeros((480, 640, 3), dtype=np.uint8), 0) is None
    tracker.close()
    assert detector.closed


def test_offline_missing_model_has_actionable_error(tmp_path):
    with pytest.raises(TrackingBackendError, match="Baixe manualmente"):
        ensure_face_model(tmp_path / "missing.task", allow_download=False)


def test_installed_tasks_api_rgb_conversion_and_increasing_timestamps(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from mediapipe.tasks.python import vision

    import src.eye_tracker as module

    calls = []
    options = []

    class NativeStandIn:
        def detect_for_video(self, image, timestamp):
            calls.append((image.numpy_view().copy(), timestamp))
            return SimpleNamespace(face_landmarks=[])

        def close(self):
            pass

    monkeypatch.setattr(module, "ensure_face_model", lambda *args, **kwargs: tmp_path / "fake.task")

    def create(opts):
        options.append(opts)
        return NativeStandIn()

    monkeypatch.setattr(vision.FaceLandmarker, "create_from_options", create)
    tracker = module.MediaPipeFaceLandmarker(allow_download=False)
    bgr = np.zeros((2, 2, 3), dtype=np.uint8)
    bgr[:, :, 0] = 10
    bgr[:, :, 2] = 30
    tracker.detect(bgr, 5)
    tracker.detect(bgr, 5)
    tracker.detect(bgr, 1)
    assert [t for _, t in calls] == [5, 6, 7]
    assert tuple(calls[0][0][0, 0]) == (30, 0, 10)
    assert options[0].running_mode == vision.RunningMode.VIDEO
    tracker.close()


def test_eye_normalization_invariant_to_rotation_in_pixel_space():
    points = landmarks()
    ids = (33, 133, 159, 145, 468)
    original = _projected_eye_geometry(points, *ids, 640, 480)
    angle = 0.4
    matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    changed = points.copy()
    pixels = points[:, :2] * [640, 480]
    changed[:, :2] = ((pixels - [320, 240]) @ matrix.T + [320, 240]) / [640, 480]
    assert _projected_eye_geometry(changed, *ids, 640, 480)[:3] == pytest.approx(original[:3])
