"""Application entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from PySide6.QtWidgets import QApplication, QMessageBox

from ..paths import APP_NAME, APP_VERSION, data_dir
from ..storage import Storage
from .main_window import MainWindow
from .startup_dialog import StartupDialog
from .theme import apply_theme


def run(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GazeEconomics — MVP de eye tracking e decisões")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="pré-seleciona o modo demonstração com dados sintéticos",
    )
    args, qt_args = parser.parse_known_args(argv)

    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName("GazeEconomics")
    apply_theme(app)

    screen = app.primaryScreen()
    if screen is None:
        QMessageBox.critical(None, "GazeEconomics", "Nenhuma tela foi detectada.")
        return 1
    geometry = screen.geometry()

    startup = StartupDialog(default_demo=args.demo)
    if startup.exec() != StartupDialog.DialogCode.Accepted:
        return 0

    data_directory = data_dir()
    data_directory.mkdir(parents=True, exist_ok=True)
    try:
        storage = Storage(data_directory / "gazeeconomics.sqlite3")
        session = storage.create_session(
            startup.participant_id,
            is_synthetic=startup.is_synthetic,
            screen_width=geometry.width(),
            screen_height=geometry.height(),
        )
        storage.record_consent(session.session_id)
    except Exception as exc:
        QMessageBox.critical(None, "GazeEconomics", f"Não foi possível abrir o banco local:\n{exc}")
        return 1

    try:
        window = MainWindow(
            storage,
            session,
            geometry,
            is_synthetic=startup.is_synthetic,
        )
    except Exception as exc:
        storage.close()
        QMessageBox.critical(None, "GazeEconomics", f"Falha ao iniciar a interface:\n{exc}")
        return 1
    window.show()
    window.raise_()
    window.activateWindow()
    return app.exec()
