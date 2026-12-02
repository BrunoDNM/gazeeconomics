"""Main application window and orchestration."""

from __future__ import annotations

import os
import re
from pathlib import Path

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..analysis import summarize_trials, trials_to_csv
from ..calibration import calibration_summary
from ..demo import build_demo_calibration
from ..experiment import DEFAULT_CONFIGS
from ..storage import SessionInfo, Storage, StorageError
from ..validation import validate_fixed_model
from .calibration_dialog import CalibrationDialog
from .demo_source import DemoGazeSource
from .experiment_window import ExperimentWindow
from .gaze_overlay import GazeTestOverlay
from .pages import CalibrationPage, ExperimentPage, GazePage, PrivacyPage, ResultsPage
from .tracking_worker import TrackingWorker
from .validation_dialog import VALIDATION_TARGETS, IndependentValidationDialog
from .widgets import BrandMark, Pill, button, label

PAGE_TITLES = (
    ("Calibração do olhar", "Nove pontos de treino e quatro pontos de validação independente."),
    ("Teste de olhar", "Marcador em tela cheia; o cursor real do sistema não é movido."),
    (
        "Experimento econômico",
        "Alternativas hipotéticas com atenção registrada em segundo plano.",
    ),
    ("Resultados", "Atenção aproximada, escolhas e qualidade do rastreamento."),
    ("Privacidade e dados", "Tudo permanece neste computador; você pode excluir sessões."),
)
DEMO_TRIALS = 12


class MainWindow(QMainWindow):
    def __init__(
        self,
        storage: Storage,
        session: SessionInfo,
        screen_geometry: QRect,
        *,
        is_synthetic: bool,
    ) -> None:
        super().__init__()
        self.storage = storage
        self.session = session
        self.screen_geometry = QRect(screen_geometry)
        self.is_synthetic = is_synthetic
        self.active_calibration = None
        self._provider = None
        self._last_provider_error = ""
        self._closed = False
        self.trial_configs = list(
            DEFAULT_CONFIGS[:DEMO_TRIALS] if is_synthetic else DEFAULT_CONFIGS
        )
        self.setWindowTitle(f"GazeEconomics — {session.participant_id}")
        self.resize(1220, 830)
        self.setMinimumSize(1020, 700)
        self._build_ui()
        self._initialize_session_data()
        self._refresh_all()
        self._wire_pages()
        self._set_page(0)
        self._maybe_generate_demo_calibration(silent=True)

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.setCentralWidget(central)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(250)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(18, 22, 18, 18)
        sidebar_layout.setSpacing(4)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(11)
        brand_row.addWidget(BrandMark())
        brand_box = QVBoxLayout()
        brand_box.setSpacing(0)
        brand_title = label("GazeEconomics", "brand")
        brand_title.setStyleSheet("font-size: 18px; font-weight: 700; letter-spacing: 0.4px;")
        brand_box.addWidget(brand_title)
        brand_box.addWidget(label("Piloto local · v0.2", "small"))
        brand_row.addLayout(brand_box)
        brand_row.addStretch(1)
        sidebar_layout.addLayout(brand_row)
        sidebar_layout.addSpacing(26)
        section = label("NAVEGAÇÃO", "small")
        section.setStyleSheet("letter-spacing: 1px;")
        sidebar_layout.addWidget(section)
        sidebar_layout.addSpacing(6)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        nav_labels = (
            "Calibração",
            "Teste de olhar",
            "Experimento",
            "Resultados",
            "Privacidade e dados",
        )
        for index, text in enumerate(nav_labels):
            nav = button(text, "ghost")
            nav.setProperty("nav", True)
            nav.setCheckable(True)
            self.nav_group.addButton(nav, index)
            sidebar_layout.addWidget(nav)
        self.nav_group.idClicked.connect(self._set_page)
        sidebar_layout.addStretch(1)

        self.sidebar_mode = Pill(
            "DADOS SINTÉTICOS" if self.is_synthetic else "WEBCAM LOCAL",
            "demo" if self.is_synthetic else "good",
        )
        sidebar_layout.addWidget(self.sidebar_mode)
        self.sidebar_participant = label(self.session.participant_id, "cardTitle", word_wrap=True)
        sidebar_layout.addWidget(self.sidebar_participant)
        self.sidebar_session = label("", "small", word_wrap=True)
        sidebar_layout.addWidget(self.sidebar_session)
        sidebar_layout.addSpacing(6)
        sidebar_layout.addWidget(
            label(
                "Processamento local.\nNenhuma imagem sai do computador.",
                "small",
                word_wrap=True,
            )
        )
        root.addWidget(sidebar)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(80)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(26, 12, 24, 12)
        header_layout.setSpacing(12)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.header_title = label("", "pageTitle")
        self.header_subtitle = label("", "muted")
        title_box.addWidget(self.header_title)
        title_box.addWidget(self.header_subtitle)
        header_layout.addLayout(title_box)
        header_layout.addStretch(1)
        self.participant_pill = Pill(self.session.participant_id, "info")
        header_layout.addWidget(self.participant_pill)
        self.screen_pill = Pill(
            f"{self.screen_geometry.width()}×{self.screen_geometry.height()}", "neutral"
        )
        header_layout.addWidget(self.screen_pill)
        self.mode_pill = Pill(
            "DADOS SINTÉTICOS" if self.is_synthetic else "WEBCAM LOCAL",
            "demo" if self.is_synthetic else "good",
        )
        header_layout.addWidget(self.mode_pill)
        self.camera_pill = Pill("Câmera inativa", "neutral")
        header_layout.addWidget(self.camera_pill)
        content_layout.addWidget(header)

        self.stack = QStackedWidget()
        content_layout.addWidget(self.stack, 1)
        root.addWidget(content, 1)

        self.calibration_page = CalibrationPage(self.is_synthetic)
        self.gaze_page = GazePage(self.is_synthetic)
        self.experiment_page = ExperimentPage(self.is_synthetic, len(self.trial_configs))
        self.results_page = ResultsPage(self.is_synthetic)
        self.privacy_page = PrivacyPage()
        for page in (
            self.calibration_page,
            self.gaze_page,
            self.experiment_page,
            self.results_page,
            self.privacy_page,
        ):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(page)
            self.stack.addWidget(scroll)
        if self.is_synthetic:
            self.camera_pill.update_status("Sem webcam · demo", "demo")

    def _wire_pages(self) -> None:
        self.calibration_page.calibrate_requested.connect(self._run_calibration)
        self.calibration_page.validate_requested.connect(self._run_independent_validation)
        self.gaze_page.test_requested.connect(self._run_gaze_test)
        self.experiment_page.start_requested.connect(self._run_experiment)
        self.experiment_page.results_requested.connect(lambda: self._set_page(3))
        self.results_page.refresh_requested.connect(self._refresh_results)
        self.results_page.export_requested.connect(self._export_csv)
        self.results_page.delete_requested.connect(self._delete_current_session)
        self.privacy_page.delete_session_requested.connect(self._delete_session)
        self.privacy_page.delete_all_requested.connect(self._delete_all_sessions)

    def _set_page(self, index: int) -> None:
        if not 0 <= index < self.stack.count():
            return
        self.stack.setCurrentIndex(index)
        button = self.nav_group.button(index)
        if button is not None and not button.isChecked():
            button.setChecked(True)
        title, subtitle = PAGE_TITLES[index]
        self.header_title.setText(title)
        self.header_subtitle.setText(subtitle)
        if index == 0:
            self._refresh_state()
        elif index == 1:
            self._refresh_state()
        elif index == 2:
            self._refresh_state()
        elif index == 3:
            self._refresh_results()
        elif index == 4:
            self._refresh_privacy()

    # ------------------------------------------------------------- session data

    def _initialize_session_data(self) -> None:
        self.sidebar_session.setText(
            f"Sessão {self.session.session_id.split('_')[-1][:8].upper()} · "
            f"{self.screen_geometry.width()}×{self.screen_geometry.height()}"
        )
        self.participant_pill.update_status(self.session.participant_id, "info")
        try:
            self.active_calibration = self.storage.get_active_calibration(self.session.session_id)
        except StorageError as exc:
            self.active_calibration = None
            self.calibration_page.error_banner.setText(str(exc))
            self.calibration_page.error_banner.show()

    def _refresh_all(self) -> None:
        self._refresh_state()
        self._refresh_results()
        self._refresh_privacy()

    def _refresh_state(self) -> None:
        try:
            session = self.storage.get_session(self.session.session_id)
            if session is not None:
                self.session = session
            self.active_calibration = self.storage.get_active_calibration(self.session.session_id)
            trials = self.storage.load_trials(self.session.session_id)
        except StorageError as exc:
            QMessageBox.warning(self, "Dados", str(exc))
            return
        self.calibration_page.set_state(self.active_calibration)
        self.gaze_page.set_state(self.active_calibration)
        self.experiment_page.set_state(self.active_calibration, completed_trials=len(trials))
        if self.active_calibration is not None:
            self.mode_pill.update_status(
                "DADOS SINTÉTICOS" if self.is_synthetic else "WEBCAM LOCAL",
                "demo" if self.is_synthetic else "good",
            )

    def _refresh_results(self) -> None:
        try:
            records = self.storage.load_trials(self.session.session_id)
            calibration = self.storage.get_active_calibration(self.session.session_id)
            session = self.storage.get_session(self.session.session_id)
        except StorageError as exc:
            QMessageBox.warning(self, "Resultados", str(exc))
            return
        if session is None:
            return
        self.session = session
        summary = summarize_trials(records)
        self.results_page.set_data(records, summary, calibration, session)

    def _refresh_privacy(self) -> None:
        try:
            sessions = self.storage.list_sessions()
            stats = self.storage.storage_stats()
        except StorageError as exc:
            QMessageBox.warning(self, "Privacidade", str(exc))
            return
        self.privacy_page.set_data(
            sessions,
            self.session.session_id,
            stats,
            str(self.storage.db_path),
        )

    # ------------------------------------------------------------ calibration

    def _run_calibration(self) -> None:
        if self.is_synthetic:
            self._maybe_generate_demo_calibration(silent=False, force=True)
            return
        provider = self._create_provider(model=None, demo=False)
        if provider is None:
            return
        dialog = CalibrationDialog(
            provider,
            self.screen_geometry.width(),
            self.screen_geometry.height(),
            self,
        )
        dialog.setGeometry(self.screen_geometry)
        provider.start()
        result_code = dialog.run()
        self._stop_provider()
        if result_code != CalibrationDialog.DialogCode.Accepted:
            return
        result = dialog.calibration_result
        if result is None:
            return
        try:
            self.storage.save_calibration(self.session.session_id, result)
        except (StorageError, ValueError) as exc:
            QMessageBox.critical(self, "Calibração", f"Não foi possível salvar:\n{exc}")
            return
        self._refresh_state()
        self._refresh_results()
        metrics = result.metrics
        QMessageBox.information(
            self,
            "Calibração salva",
            "Calibração ativa.\n\n"
            + calibration_summary(metrics)
            + "\n\nA precisão real pode variar com iluminação, pose e distância.",
        )

    def _run_independent_validation(self) -> None:
        cal = self.active_calibration
        if cal is None:
            QMessageBox.information(self, "Validação", "Conclua a calibração primeiro.")
            return
        provider = self._create_provider(cal.model, demo=self.is_synthetic)
        if provider is None:
            return
        dialog = IndependentValidationDialog(
            provider, self.screen_geometry, synthetic=self.is_synthetic, parent=self
        )
        provider.start()
        result = dialog.run()
        self._stop_provider()
        if result != QDialog.DialogCode.Accepted:
            return
        try:
            targets = {(s.target_x, s.target_y) for s in dialog.samples}
            if targets != set(VALIDATION_TARGETS) or any(
                sum((s.target_x, s.target_y) == t for s in dialog.samples) < 5 for t in targets
            ):
                raise ValueError(
                    "Validação incompleta: todos os 12 alvos exigem cinco amostras válidas."
                )
            train = self.storage.calibration_samples(cal.calibration_id)
            report = validate_fixed_model(cal.model, train, dialog.samples)
            report["seed"] = dialog.seed
            report["synthetic"] = self.is_synthetic
            self.storage.save_validation(cal.calibration_id, dialog.samples, report)
        except ValueError as exc:
            # Persist failed attempts too; never fall back to an earlier favorable run.
            self.storage.save_validation(
                cal.calibration_id,
                dialog.samples,
                {"pilot_validation_pass": False, "error": str(exc), "synthetic": self.is_synthetic},
            )
            QMessageBox.warning(self, "Validação incompleta", str(exc))
            return
        QMessageBox.information(
            self,
            "Validação independente",
            f"Erro médio {report['metrics']['mae_px']:.1f} px lógicos; "
            f"mediana {report['metrics']['median_px']:.1f}. "
            "A avaliação por cartão será recalculada com as áreas exibidas em cada tentativa. "
            "Resultado de piloto; não certifica a webcam.",
        )

    def _maybe_generate_demo_calibration(self, *, silent: bool, force: bool = False) -> None:
        if not self.is_synthetic:
            return
        if self.active_calibration is not None and not force:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = build_demo_calibration(
                self.screen_geometry.width(), self.screen_geometry.height()
            )
            self.storage.save_calibration(self.session.session_id, result, is_synthetic=True)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(
                self,
                "Calibração sintética",
                f"Não foi possível gerar a calibração de demonstração:\n{exc}",
            )
            return
        finally:
            if QApplication.overrideCursor() is not None:
                QApplication.restoreOverrideCursor()
        self._refresh_state()
        self._refresh_results()
        if not silent:
            metrics = result.metrics
            QMessageBox.information(
                self,
                "Calibração sintética",
                "Calibração de demonstração gerada (dados sintéticos).\n\n"
                + calibration_summary(metrics)
                + "\n\nEla testa o pipeline com dados artificiais e não valida webcam.",
            )

    # --------------------------------------------------------------- providers

    def _create_provider(self, model, *, demo: bool):
        if any(worker.isRunning() for worker in self.findChildren(TrackingWorker)):
            QMessageBox.information(self, "Câmera", "Aguarde a liberação da câmera anterior.")
            return None
        self._last_provider_error = ""
        if demo:
            provider = DemoGazeSource(model, self.screen_geometry, self)
            self.camera_pill.update_status("Olhar sintético (mouse)", "demo")
            provider.error.connect(self._on_provider_error)
            self._provider = provider
            return provider
        camera_index = int(os.environ.get("GAZEEX_CAMERA_INDEX", "0"))
        provider = TrackingWorker(camera_index=camera_index, parent=self)
        provider.set_model(model)
        provider.error.connect(self._on_provider_error)
        provider.status_changed.connect(self._on_provider_status)
        self.camera_pill.update_status("Iniciando câmera…", "info")
        self._provider = provider
        return provider

    def _on_provider_error(self, message: str) -> None:
        self._last_provider_error = message
        self.camera_pill.update_status("Câmera com erro", "bad")

    def _on_provider_status(self, message: str) -> None:
        if "parada" in message.lower():
            self.camera_pill.update_status("Câmera inativa", "neutral")
        elif "procure" in message.lower() or "procurando" in message.lower():
            self.camera_pill.update_status("Câmera ativa", "good")
        elif "erro" in message.lower() or "falha" in message.lower():
            self.camera_pill.update_status("Câmera com erro", "bad")

    def _stop_provider(self) -> None:
        provider = self._provider
        self._provider = None
        if provider is None:
            return
        try:
            provider.stop()
        except Exception:
            pass
        if isinstance(provider, TrackingWorker):
            finished = provider.wait(5000)
            if finished:
                provider.deleteLater()
            else:
                # Avoid destroying a running QThread.  It will clean itself up
                # when OpenCV releases the camera.
                provider.finished.connect(provider.deleteLater)
                self._last_provider_error = self._last_provider_error or (
                    "A câmera ainda está sendo liberada em segundo plano."
                )
            self.camera_pill.update_status("Câmera inativa", "neutral")
        else:
            provider.deleteLater()
            self.camera_pill.update_status(
                "Sem webcam · demo" if self.is_synthetic else "Câmera inativa", "neutral"
            )

    def _run_gaze_test(self) -> None:
        if self.active_calibration is None:
            QMessageBox.warning(
                self, "Teste de olhar", "Conclua a calibração antes de abrir o teste."
            )
            return
        model = self.active_calibration.model
        provider = self._create_provider(model, demo=self.is_synthetic)
        if provider is None:
            return
        metrics = self.active_calibration.metrics
        overlay = GazeTestOverlay(
            provider,
            calibration=metrics,
            screen_geometry=self.screen_geometry,
            is_synthetic=self.is_synthetic,
            parent=self,
        )
        provider.start()
        overlay.run()
        self._stop_provider()
        if self._last_provider_error:
            QMessageBox.warning(self, "Teste de olhar", self._last_provider_error)

    def _run_experiment(self) -> None:
        if self.active_calibration is None:
            QMessageBox.warning(
                self,
                "Experimento",
                "Conclua a calibração antes de iniciar o experimento.",
            )
            return
        metrics = self.active_calibration.metrics
        if metrics is not None and metrics.label == "limitada":
            answer = QMessageBox.question(
                self,
                "Calibração limitada",
                "A calibração tem erro de validação alto. As métricas de atenção "
                "podem ser pouco confiáveis. Deseja continuar mesmo assim?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        before = len(self.storage.load_trials(self.session.session_id))
        model = self.active_calibration.model
        provider = self._create_provider(model, demo=self.is_synthetic)
        if provider is None:
            return
        window = ExperimentWindow(
            provider,
            self.storage,
            self.session.session_id,
            self.active_calibration,
            is_synthetic=self.is_synthetic,
            configs=self.trial_configs,
            screen_geometry=self.screen_geometry,
            parent=self,
        )
        provider.start()
        window.run()
        self._stop_provider()
        after = len(self.storage.load_trials(self.session.session_id))
        self._refresh_state()
        self._refresh_results()
        if after > before:
            self._set_page(3)
        if self._last_provider_error:
            QMessageBox.warning(self, "Experimento", self._last_provider_error)

    # ------------------------------------------------------------------ export

    def _export_csv(self) -> None:
        records = self.storage.load_trials(self.session.session_id)
        if not records:
            QMessageBox.information(self, "Exportar CSV", "Não há tentativas para exportar.")
            return
        safe_participant = re.sub(r"[^A-Za-z0-9._-]+", "_", self.session.participant_id)
        default_name = (
            Path.home() / f"gazeeconomics_{safe_participant}_{self.session.session_id[-6:]}.csv"
        )
        filename, _ = QFileDialog.getSaveFileName(
            self, "Exportar dados da sessão", str(default_name), "CSV (*.csv)"
        )
        if not filename:
            return
        calibration = self.storage.get_active_calibration(self.session.session_id)
        metadata = {
            "aplicativo": "GazeEconomics MVP",
            "participante_pseudonimo": self.session.participant_id,
            "sessao": self.session.session_id,
            "inicio": self.session.started_at,
            "modo": "sintetico" if self.session.is_synthetic else "webcam",
            "calibracao": calibration_summary(calibration.metrics) if calibration else "nenhuma",
            "aviso": (
                "Métricas de atenção aproximadas por webcam. "
                "Dados sintéticos não representam olhar real."
                if self.is_synthetic
                else "Métricas de atenção aproximadas por webcam; não são validação científica."
            ),
        }
        try:
            text = trials_to_csv(records, metadata)
            Path(filename).write_text(text, encoding="utf-8-sig")
        except OSError as exc:
            QMessageBox.critical(self, "Exportar CSV", f"Falha ao gravar o arquivo:\n{exc}")
            return
        QMessageBox.information(
            self,
            "Exportar CSV",
            f"Dados agregados por tentativa exportados para:\n{filename}\n\n"
            "O CSV não contém imagens e não inclui todas as amostras brutas de olhar.",
        )

    # --------------------------------------------------------------- deletion

    def _delete_current_session(self) -> None:
        count = len(self.storage.load_trials(self.session.session_id))
        answer = QMessageBox.warning(
            self,
            "Excluir sessão",
            "Excluir a sessão atual?\n\n"
            f"Isso remove {count} tentativa(s), a calibração e todas as amostras "
            "de olhar desta sessão. Uma nova sessão vazia será criada para que "
            "você continue no aplicativo.\n\nEsta ação não pode ser desfeita.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._reset_with_new_session()

    def _delete_session(self, session_id: str) -> None:
        session = self.storage.get_session(session_id)
        if session is None:
            self._refresh_privacy()
            return
        if session_id == self.session.session_id:
            self._delete_current_session()
            return
        answer = QMessageBox.warning(
            self,
            "Excluir sessão",
            f"Excluir a sessão de {session.participant_id} iniciada em "
            f"{session.started_at}?\n\nCalibração, tentativas e amostras de olhar "
            "serão removidas. Esta ação não pode ser desfeita.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.storage.delete_session(session_id)
        except StorageError as exc:
            QMessageBox.critical(self, "Excluir sessão", str(exc))
            return
        self._refresh_privacy()

    def _delete_all_sessions(self) -> None:
        answer = QMessageBox.warning(
            self,
            "Excluir todos os dados",
            "Excluir TODAS as sessões armazenadas neste computador?\n\n"
            "Calibrações, tentativas e amostras de olhar serão removidas "
            "permanentemente. Uma nova sessão vazia será criada para manter o "
            "aplicativo aberto.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.storage.delete_all_sessions()
        except StorageError as exc:
            QMessageBox.critical(self, "Excluir dados", str(exc))
            return
        self._reset_with_new_session(created_by_delete_all=True)

    def _reset_with_new_session(self, *, created_by_delete_all: bool = False) -> None:
        self._stop_provider()
        try:
            if not created_by_delete_all:
                self.storage.delete_session(self.session.session_id)
            session = self.storage.create_session(
                self.session.participant_id,
                is_synthetic=self.is_synthetic,
                screen_width=self.screen_geometry.width(),
                screen_height=self.screen_geometry.height(),
            )
        except (StorageError, ValueError) as exc:
            QMessageBox.critical(self, "Nova sessão", f"Falha ao criar nova sessão:\n{exc}")
            return
        self.storage.record_consent(session.session_id)
        self.session = session
        self.active_calibration = None
        self.sidebar_participant.setText(session.participant_id)
        self.sidebar_session.setText(
            f"Sessão {session.session_id.split('_')[-1][:8].upper()} · "
            f"{self.screen_geometry.width()}×{self.screen_geometry.height()}"
        )
        self.participant_pill.update_status(session.participant_id, "info")
        self.setWindowTitle(f"GazeEconomics — {session.participant_id}")
        self._refresh_all()
        if self.is_synthetic:
            self._maybe_generate_demo_calibration(silent=True, force=True)
        self._set_page(0)
        QMessageBox.information(
            self,
            "Sessão excluída",
            "Os dados foram removidos e uma nova sessão vazia foi iniciada.",
        )

    # ------------------------------------------------------------------ close

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._closed:
            event.accept()
            return
        self._closed = True
        self._stop_provider()
        if any(worker.isRunning() for worker in self.findChildren(TrackingWorker)):
            self._closed = False
            self.camera_pill.update_status("Encerrando câmera…", "warn")
            event.ignore()
            QTimer.singleShot(250, self.close)
            return
        try:
            self.storage.end_session(self.session.session_id)
        except Exception:
            pass
        try:
            self.storage.close()
        except Exception:
            pass
        event.accept()
