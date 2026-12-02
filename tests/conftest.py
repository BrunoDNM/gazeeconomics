import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from src.demo import build_demo_calibration
from src.storage import Storage


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    yield application


@pytest.fixture(scope="session")
def calibration():
    return build_demo_calibration(1440, 900)


@pytest.fixture
def storage(tmp_path):
    with Storage(tmp_path / "test.sqlite3") as database:
        yield database


@pytest.fixture
def session(storage):
    return storage.create_session("P-TEST", is_synthetic=True, screen_width=1440, screen_height=900)
