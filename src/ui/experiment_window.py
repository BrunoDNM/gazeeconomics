"""Full-screen economic decision experiment with background gaze capture."""

from __future__ import annotations

import hashlib
import random
import secrets
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime

from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..analysis import SessionSummary, summarize_trials
from ..calibration import CalibrationResult
from ..experiment import (
    Alternative,
    Trial,
    TrialConfig,
    TrialGazeRecorder,
    TrialRecord,
    finalize_trial,
    format_brl,
    generate_trials,
)
from ..models import GazeSample, quality_label
from ..protocol import PROTOCOL, fingerprint, runtime_versions, source_fingerprint
from ..storage import Storage, StorageError
from ..validation import validate_fixed_model
from .theme import ACCENT, MUTED
from .widgets import (
    Banner,
    Card,
    MetricTile,
    Pill,
    button,
    label,
    repolish,
    set_quality_pill,
)

TRIAL_TIMEOUT_S = 20.0
FIXATION_MS = 750
FEEDBACK_MS = 420


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ChoiceCard(QFrame):
    clicked = Signal()

    def __init__(self, side: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.side = side
        self.alternative: Alternative | None = None
        self.setProperty("choice", True)
        self.setProperty("hovered", False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumSize(360, 300)
        self.setMaximumWidth(520)
        self.setStyleSheet(
            """
            QFrame[choice="true"] {
                background-color: #0F1C2E;
                border: 1px solid #223A58;
                border-radius: 18px;
            }
            QFrame[choice="true"][hovered="true"] {
                background-color: #13243A;
                border: 1px solid #2DD4BF;
            }
            QFrame[choice="true"][disabled="true"] {
                background-color: #0C1727;
                border: 1px solid #192B43;
            }
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 26, 30, 24)
        layout.setSpacing(8)
        top = QHBoxLayout()
        self.side_label = label("OPÇÃO ESQUERDA" if side == "left" else "OPÇÃO DIREITA", "small")
        top.addWidget(self.side_label)
        top.addStretch(1)
        self.key_label = Pill("←" if side == "left" else "→", "neutral")
        top.addWidget(self.key_label)
        layout.addLayout(top)
        layout.addStretch(1)
        self.amount_label = label("", "metric", alignment=Qt.AlignmentFlag.AlignHCenter)
        font = self.amount_label.font()
        font.setPointSize(36)
        font.setWeight(font.Weight.Bold)
        self.amount_label.setFont(font)
        self.amount_label.setStyleSheet("color: #F8FAFC;")
        self.chance_label = label("", "sectionTitle", alignment=Qt.AlignmentFlag.AlignHCenter)
        self.detail_label = label(
            "", "muted", word_wrap=True, alignment=Qt.AlignmentFlag.AlignHCenter
        )
        layout.addWidget(self.amount_label)
        layout.addWidget(self.chance_label)
        layout.addWidget(self.detail_label)
        layout.addStretch(1)
        layout.addWidget(
            label(
                "Clique na opção ou use a tecla indicada",
                "small",
                alignment=Qt.AlignmentFlag.AlignHCenter,
            )
        )

    def set_alternative(self, alternative: Alternative) -> None:
        self.alternative = alternative
        self.setEnabled(True)
        if alternative.kind == "safe":
            self.amount_label.setText(format_brl(alternative.amount))
            self.chance_label.setText("com certeza")
            self.detail_label.setText("Valor garantido nesta escolha hipotética.")
        else:
            self.amount_label.setText(format_brl(alternative.amount))
            self.chance_label.setText(f"com {alternative.probability * 100:.0f}% de chance")
            self.detail_label.setText(
                f"Caso contrário: {format_brl(0)} "
                f"({100 - alternative.probability * 100:.0f}% de chance)."
            )
        self.setProperty("hovered", False)
        repolish(self)

    def set_enabled(self, enabled: bool) -> None:
        self.setEnabled(enabled)
        self.setProperty("disabled", not enabled)
        repolish(self)

    def enterEvent(self, event) -> None:  # noqa: N802
        if self.isEnabled():
            self.setProperty("hovered", True)
            repolish(self)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.setProperty("hovered", False)
        repolish(self)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self.isEnabled() and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class FixationCanvas(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.progress = 0.0
        self.trial_text = ""
        self.quality_text = ""

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#050B15"))
        width = self.width()
        height = self.height()
        painter.setPen(QColor(MUTED))
        font = painter.font()
        font.setPointSize(12)
        painter.setFont(font)
        painter.drawText(
            QRectF(0, 36, width, 26),
            Qt.AlignmentFlag.AlignCenter,
            self.trial_text,
        )
        painter.setPen(QPen(QColor(45, 212, 191, 160), 2))
        cx, cy = width / 2, height / 2
        painter.drawLine(int(cx - 18), int(cy), int(cx + 18), int(cy))
        painter.drawLine(int(cx), int(cy - 18), int(cx), int(cy + 18))
        painter.setPen(QPen(QColor(45, 212, 191, 60), 1))
        painter.drawEllipse(QRectF(cx - 33, cy - 33, 66, 66))
        painter.setPen(QColor(MUTED))
        painter.drawText(
            QRectF(0, height - 68, width, 24),
            Qt.AlignmentFlag.AlignCenter,
            "Prepare-se…",
        )
        painter.setPen(QColor("#5E7189"))
        font.setPointSize(10)
        painter.setFont(font)
        painter.drawText(
            QRectF(0, height - 42, width, 20),
            Qt.AlignmentFlag.AlignCenter,
            self.quality_text,
        )
        painter.end()


class ExperimentWindow(QDialog):
    def __init__(
        self,
        provider,
        storage: Storage,
        session_id: str,
        calibration: CalibrationResult,
        *,
        is_synthetic: bool,
        configs: Sequence[TrialConfig],
        screen_geometry,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Experimento econômico — GazeEconomics")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setGeometry(screen_geometry)
        self._provider = provider
        self._storage = storage
        self._session_id = session_id
        self._calibration = calibration
        self._is_synthetic = is_synthetic
        self._configs = list(configs)
        self._seed = secrets.randbits(32)
        self._rng = random.Random(self._seed)
        self._versions = runtime_versions()
        self._source_sha256 = source_fingerprint()
        self.trials: list[Trial] = []
        self.records: list[TrialRecord] = []
        self._trial_index = 0
        self._current_trial: Trial | None = None
        self._recorder: TrialGazeRecorder | None = None
        self._trial_start_monotonic = 0.0
        self._trial_started_wall = ""
        self._recording = False
        self._choosing = False
        self._finished = False
        self._error_text = ""
        self._last_quality = 0.0
        self._face_visible = False
        self._build_ui()
        self._connect_provider()
        self._fixation_timer = QTimer(self)
        self._fixation_timer.setSingleShot(True)
        self._fixation_timer.timeout.connect(self._show_choice)
        self._feedback_timer = QTimer(self)
        self._feedback_timer.setSingleShot(True)
        self._feedback_timer.timeout.connect(self._next_fixation)
        self._timeout_timer = QTimer(self)
        self._timeout_timer.setSingleShot(True)
        self._timeout_timer.timeout.connect(lambda: self._make_choice(None, timeout=True))

    # ------------------------------------------------------------------- UI

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        root.addWidget(self.stack)
        self._build_intro_page()
        self._build_fixation_page()
        self._build_choice_page()
        self._build_complete_page()

    def _build_intro_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(34, 28, 34, 28)
        layout.setSpacing(14)
        header = QHBoxLayout()
        header.addWidget(label("Experimento econômico", "pageTitle"))
        header.addStretch(1)
        if self._is_synthetic:
            header.addWidget(Pill("DADOS SINTÉTICOS", "demo"))
        self.intro_face_pill = Pill("Procurando rosto…", "warn")
        header.addWidget(self.intro_face_pill)
        layout.addLayout(header)
        layout.addWidget(
            Banner(
                "Recompensas hipotéticas, sem pagamento real. Não há resposta certa ou errada.",
                "warning",
            )
        )
        self.error_banner = Banner("", "warning")
        self.error_banner.hide()
        layout.addWidget(self.error_banner)
        if self._is_synthetic:
            layout.addWidget(
                Banner(
                    "MODO DEMONSTRAÇÃO: o olhar registrado é sintético e segue a posição "
                    "do mouse. Nenhuma webcam é usada. As métricas não têm validade científica.",
                    "synthetic",
                )
            )
        layout.addStretch(1)
        content = QHBoxLayout()
        content.setSpacing(16)
        instructions = Card()
        instructions.body.setSpacing(10)
        instructions.body.addWidget(label("Como funciona", "sectionTitle"))
        instructions.body.addWidget(
            label(
                "A cada tentativa você verá duas alternativas monetárias. "
                "Escolha a que preferir usando as setas ← → ou clicando em um cartão.\n\n"
                "O olhar é registrado em segundo plano apenas entre o aparecimento "
                "das alternativas e a sua escolha. Não há feedback de ganho ou perda.",
                "muted",
                word_wrap=True,
            )
        )
        steps = QHBoxLayout()
        for number, text in (
            ("1", "Ponto de fixação"),
            ("2", "Duas alternativas"),
            ("3", "Escolha com ← ou →"),
        ):
            box = QVBoxLayout()
            num = label(number, "metricSmall")
            num.setStyleSheet(f"color: {ACCENT};")
            box.addWidget(num)
            box.addWidget(label(text, "small", word_wrap=True))
            steps.addLayout(box, 1)
        instructions.body.addLayout(steps)
        instructions.body.addWidget(
            label(
                "A posição esquerda/direita é randomizada a cada sessão. "
                "Recompensas são apenas hipotéticas.",
                "small",
                word_wrap=True,
            )
        )
        content.addWidget(instructions, 3)

        setup = Card()
        setup.body.setSpacing(8)
        setup.body.addWidget(label("Sessão", "sectionTitle"))
        setup.body.addWidget(label(f"{len(self._configs)} tentativas", "metricSmall"))
        setup.body.addWidget(
            label(
                "Atenção e escolhas são salvas localmente por tentativa. Nenhum vídeo é gravado.",
                "small",
                word_wrap=True,
            )
        )
        setup.body.addWidget(label("Calibração", "cardTitle"))
        metrics = self._calibration.metrics
        if metrics:
            setup.body.addWidget(
                label(
                    f"Erro mediano {metrics.median_px:.0f} px · qualidade {metrics.label}",
                    "small",
                    word_wrap=True,
                )
            )
        setup.body.addStretch(1)
        self.start_button = button("Começar experimento", "primary")
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self._start_experiment)
        setup.body.addWidget(self.start_button)
        cancel = button("Cancelar", "ghost")
        cancel.clicked.connect(self.reject)
        setup.body.addWidget(cancel)
        content.addWidget(setup, 2)
        layout.addLayout(content, 3)
        layout.addStretch(1)
        self.intro_status = label("Aguardando o rastreamento…", "small")
        layout.addWidget(self.intro_status)
        self.stack.addWidget(page)
        self.intro_page = page

    def _build_fixation_page(self) -> None:
        self.fixation_canvas = FixationCanvas()
        self.stack.addWidget(self.fixation_canvas)

    def _build_choice_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(34, 24, 34, 24)
        layout.setSpacing(12)
        header = QHBoxLayout()
        self.progress_label = label("Tentativa 1 de 1", "sectionTitle")
        header.addWidget(self.progress_label)
        header.addStretch(1)
        self.hypothetical_pill = Pill("RECOMPENSAS HIPOTÉTICAS", "neutral")
        header.addWidget(self.hypothetical_pill)
        if self._is_synthetic:
            header.addWidget(Pill("DADOS SINTÉTICOS · MOUSE", "demo"))
        self.quality_pill = Pill("Qualidade —", "neutral")
        header.addWidget(self.quality_pill)
        layout.addLayout(header)
        self.hidden_banner = Banner("", "warning")
        self.hidden_banner.hide()
        layout.addWidget(self.hidden_banner)
        layout.addStretch(1)
        cards = QHBoxLayout()
        cards.setSpacing(22)
        self.left_card = ChoiceCard("left")
        self.right_card = ChoiceCard("right")
        self.left_card.clicked.connect(lambda: self._make_choice("left"))
        self.right_card.clicked.connect(lambda: self._make_choice("right"))
        cards.addStretch(1)
        cards.addWidget(self.left_card, 1)
        cards.addWidget(self.right_card, 1)
        cards.addStretch(1)
        layout.addLayout(cards, 5)
        layout.addStretch(1)
        footer = QHBoxLayout()
        self.instruction_label = label(
            "← escolher a opção da esquerda          → escolher a opção da direita",
            "muted",
        )
        footer.addWidget(self.instruction_label)
        footer.addStretch(1)
        self.trial_quality_label = label("", "small")
        footer.addWidget(self.trial_quality_label)
        layout.addLayout(footer)
        self.stack.addWidget(page)
        self.choice_page = page

    def _build_complete_page(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(34, 34, 34, 34)
        layout.addStretch(1)
        card = Card()
        card.setMaximumWidth(800)
        card.body.setSpacing(12)
        card.body.addWidget(label("Experimento concluído", "pageTitle"))
        self.complete_subtitle = label("", "muted", word_wrap=True)
        card.body.addWidget(self.complete_subtitle)
        self.complete_metrics = QHBoxLayout()
        self.complete_metrics.setSpacing(10)
        self.metric_trials = MetricTile("Tentativas", "—")
        self.metric_risky = MetricTile("Escolha arriscada", "—")
        self.metric_time = MetricTile("Tempo médio", "—")
        self.metric_quality = MetricTile("Qualidade média", "—")
        for metric in (
            self.metric_trials,
            self.metric_risky,
            self.metric_time,
            self.metric_quality,
        ):
            self.complete_metrics.addWidget(metric)
        card.body.addLayout(self.complete_metrics)
        self.complete_warning = Banner("", "info")
        card.body.addWidget(self.complete_warning)
        actions = QHBoxLayout()
        actions.addStretch(1)
        results = button("Ver resultados", "primary")
        results.clicked.connect(self.accept)
        actions.addWidget(results)
        card.body.addLayout(actions)
        center = QHBoxLayout()
        center.addStretch(1)
        center.addWidget(card, 1)
        center.addStretch(1)
        layout.addLayout(center, 2)
        layout.addStretch(1)
        self.stack.addWidget(page)
        self.complete_page = page

    def _connect_provider(self) -> None:
        self._provider.sample_ready.connect(self._on_sample)
        self._provider.status_changed.connect(self._on_status)
        self._provider.error.connect(self._on_error)

    # -------------------------------------------------------------- lifecycle

    def run(self) -> int:
        self.showFullScreen()
        return self.exec()

    def _on_sample(self, sample: GazeSample) -> None:
        self._last_quality = sample.quality
        self._face_visible = sample.face_visible
        if not self._finished:
            self.intro_face_pill.update_status(
                "Rosto detectado" if sample.face_visible else "Rosto não detectado",
                "good" if sample.face_visible else "warn",
            )
            if not self.trials:
                self.start_button.setEnabled(sample.face_visible and not bool(self._error_text))
        if self.stack.currentWidget() is self.intro_page:
            self.intro_status.setText(
                "Rastreamento pronto. Posicione-se e clique em começar."
                if sample.face_visible
                else "Aguardando rosto na câmera…"
            )
        if self._recording and self._recorder is not None:
            if sample.t >= self._trial_start_monotonic - 0.001:
                self._recorder.add_sample(sample)
            self.quality_pill.update_status(
                f"Qualidade {sample.quality * 100:.0f}% · {quality_label(sample.quality)}",
                "good" if sample.quality >= 0.65 else ("warn" if sample.quality >= 0.4 else "bad"),
            )
            self.trial_quality_label.setText("Registrando olhar em segundo plano · sem marcador")
        elif self.stack.currentWidget() is self.choice_page:
            set_quality_pill(self.quality_pill, sample.quality)

    def _on_status(self, text: str) -> None:
        if self.stack.currentWidget() is self.intro_page:
            self.intro_status.setText(text)

    def _on_error(self, message: str) -> None:
        self._error_text = message
        self.error_banner.setText(message)
        self.error_banner.show()
        self.start_button.setEnabled(False)
        self.intro_status.setText("Rastreamento indisponível.")
        if self.stack.currentWidget() is self.choice_page:
            self.hidden_banner.setText(
                "O rastreamento apresentou um erro. As escolhas continuam, mas a atenção "
                "pode não ser registrada."
            )
            self.hidden_banner.show()

    def _start_experiment(self) -> None:
        if not self._face_visible and not self._is_synthetic:
            return
        previous = self._storage.load_trials(self._session_id)
        offset = max((record.trial.index for record in previous), default=0)
        self.trials = [
            replace(trial, index=trial.index + offset)
            for trial in generate_trials(self._configs, rng=self._rng)
        ]
        self.records.clear()
        self._trial_index = 0
        self._finished = False
        self._error_text = ""
        self._show_fixation()

    def _show_fixation(self) -> None:
        if self._trial_index >= len(self.trials):
            self._finish_experiment()
            return
        self._current_trial = self.trials[self._trial_index]
        assert self._current_trial is not None
        self.fixation_canvas.trial_text = f"Tentativa {self._trial_index + 1} de {len(self.trials)}"
        self.fixation_canvas.quality_text = (
            "Olhar sintético (mouse)" if self._is_synthetic else "Rastreamento em segundo plano"
        )
        self.stack.setCurrentWidget(self.fixation_canvas)
        self._fixation_timer.start(FIXATION_MS)

    def _show_choice(self) -> None:
        trial = self._current_trial
        if trial is None:
            return
        self.left_card.set_alternative(trial.left)
        self.right_card.set_alternative(trial.right)
        self._choosing = False
        self._recording = False
        self.progress_label.setText(f"Tentativa {self._trial_index + 1} de {len(self.trials)}")
        self.instruction_label.setText(
            "← escolher a opção da esquerda          → escolher a opção da direita"
        )
        self.trial_quality_label.setText("Preparando registro do olhar…")
        self.left_card.set_enabled(False)
        self.right_card.set_enabled(False)
        self.stack.setCurrentWidget(self.choice_page)
        self._trial_start_monotonic = time.monotonic()
        self._trial_started_wall = _utc_now_iso()
        QTimer.singleShot(0, self._begin_recording)

    def _begin_recording(self) -> None:
        trial = self._current_trial
        if trial is None or self._choosing or self.stack.currentWidget() is not self.choice_page:
            return
        left_rect = self._normalized_rect(self.left_card)
        right_rect = self._normalized_rect(self.right_card)
        # Software onset after layout and immediately before enabling responses.
        # This is not a physical refresh timestamp.
        self.choice_page.repaint()
        self._trial_start_monotonic = time.monotonic()
        self._trial_started_wall = _utc_now_iso()
        self._recorder = TrialGazeRecorder(
            self._trial_start_monotonic,
            left_rect,
            right_rect,
            is_synthetic=self._is_synthetic,
        )
        self._recording = True
        self.left_card.set_enabled(True)
        self.right_card.set_enabled(True)
        self.trial_quality_label.setText("Registrando olhar em segundo plano · sem marcador")
        self._timeout_timer.start(int(TRIAL_TIMEOUT_S * 1000))

    def _normalized_rect(self, widget: QWidget) -> tuple[float, float, float, float]:
        top_left = widget.mapTo(self, QPoint(0, 0))
        width = max(1, self.width())
        height = max(1, self.height())
        return (
            top_left.x() / width,
            top_left.y() / height,
            (top_left.x() + widget.width()) / width,
            (top_left.y() + widget.height()) / height,
        )

    def _make_choice(self, side: str | None, *, timeout: bool = False) -> None:
        if not self._recording or self._choosing or self._recorder is None:
            return
        self._choosing = True
        self._recording = False
        self._timeout_timer.stop()
        end = time.monotonic()
        ended_wall = _utc_now_iso()
        trial = self._current_trial
        if trial is None:
            return
        self.left_card.set_enabled(False)
        self.right_card.set_enabled(False)
        try:
            record = finalize_trial(
                session_id=self._session_id,
                trial=trial,
                started_at=self._trial_started_wall,
                ended_at=ended_wall,
                start_monotonic=self._trial_start_monotonic,
                end_monotonic=end,
                recorder=self._recorder,
                chosen_side=side,
                is_synthetic=self._is_synthetic,
                status="timeout" if timeout else "completed",
            )
            record.calibration_id = getattr(self._calibration, "calibration_id", None)
            model = self._calibration.model
            validation = None
            if record.calibration_id:
                rows = self._storage.calibration_samples(record.calibration_id)
                train = [r for r in rows if r.split == "train"]
                test = [r for r in rows if r.split == "validation"]
                latest = self._storage.latest_validation(record.calibration_id)
                if latest is not None:
                    _, test, prior_report = latest
                    if prior_report.get("error"):
                        test = []
                try:
                    validation = validate_fixed_model(
                        model, train, test, left_rect=record.left_rect, right_rect=record.right_rect
                    )
                except ValueError:
                    validation = None
            record.research_metadata = {
                "protocol": PROTOCOL,
                "protocol_sha256": fingerprint(PROTOCOL),
                "random_seed": self._seed,
                "versions": self._versions,
                "source_sha256": self._source_sha256,
                "stimulus": {
                    "safe_amount": trial.safe.amount,
                    "risky_amount": trial.risky.amount,
                    "risky_probability": trial.risky.probability,
                    "safe_on_left": trial.safe_on_left,
                },
                "model_sha256": hashlib.sha256(model.to_json().encode()).hexdigest(),
                "screen": [self.width(), self.height()],
                "device_pixel_ratio": self.devicePixelRatioF(),
                "onset_monotonic": self._trial_start_monotonic,
                "choice_monotonic": end,
                "onset_kind": "software_after_repaint_no_photodiode",
                "validation_source": latest[0]
                if record.calibration_id and latest
                else "calibration_holdout",
                "validation": validation,
                "smoothing": "OneEuro display; raw primary analysis",
            }
            self._storage.save_trial(record)
        except (StorageError, ValueError) as exc:
            QMessageBox.critical(
                self,
                "Falha ao salvar tentativa",
                f"A tentativa não pôde ser salva:\n{exc}\n\nO experimento será encerrado.",
            )
            self._recording = False
            self._timeout_timer.stop()
            self.reject()
            return
        self.records.append(record)
        self._trial_index += 1
        if timeout:
            self.instruction_label.setText("Tempo esgotado — tentativa registrada sem escolha")
        else:
            self.instruction_label.setText("Escolha registrada")
        self._feedback_timer.start(FEEDBACK_MS)

    def _next_fixation(self) -> None:
        self._choosing = False
        self._recorder = None
        if self._trial_index >= len(self.trials):
            self._finish_experiment()
        else:
            self._show_fixation()

    def _finish_experiment(self) -> None:
        self._finished = True
        summary = summarize_trials(self.records)
        self._populate_completion(summary)
        self.stack.setCurrentWidget(self.complete_page)

    def _populate_completion(self, summary: SessionSummary) -> None:
        self.complete_subtitle.setText(
            f"{summary.completed_trials} escolha(s) registrada(s) de {summary.total_trials} tentativa(s)."
        )
        self.metric_trials.set_value(
            str(summary.completed_trials), f"{summary.timed_out_trials} sem resposta"
        )
        risky = "—" if summary.risky_frequency is None else f"{summary.risky_frequency * 100:.0f}%"
        self.metric_risky.set_value(
            risky, f"{summary.risky_choices} de {summary.completed_trials} escolhas"
        )
        mean_time = (
            "—"
            if summary.mean_decision_time_s is None
            else f"{summary.mean_decision_time_s:.2f} s".replace(".", ",")
        )
        self.metric_time.set_value(mean_time, "tempo de decisão médio")
        self.metric_quality.set_value(
            f"{summary.mean_quality * 100:.0f}%", quality_label(summary.mean_quality)
        )
        if self._is_synthetic:
            self.complete_warning.setText(
                "DADOS SINTÉTICOS: esta execução demonstrou a interface e o cálculo "
                "de métricas, não a acurácia de eye tracking real."
            )
            self.complete_warning.setProperty("banner", "synthetic")
            repolish(self.complete_warning)
        elif summary.limited_quality_trials:
            self.complete_warning.setText(
                f"{summary.limited_quality_trials} tentativa(s) tiveram rastreamento "
                "limitado. Veja os avisos na aba Resultados."
            )

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            if self.stack.currentWidget() is self.complete_page:
                self.accept()
                return
            if self.stack.currentWidget() is self.intro_page:
                self.reject()
                return
            answer = QMessageBox.question(
                self,
                "Encerrar experimento",
                "Encerrar o experimento agora? As tentativas já concluídas permanecem salvas.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                self._recording = False
                self._timeout_timer.stop()
                self.reject()
            return
        if self.stack.currentWidget() is self.choice_page:
            if event.key() == Qt.Key.Key_Left:
                self._make_choice("left")
                return
            if event.key() == Qt.Key.Key_Right:
                self._make_choice("right")
                return
        if self.stack.currentWidget() is self.intro_page and event.key() in (
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Space,
        ):
            if self.start_button.isEnabled():
                self._start_experiment()
            return
        super().keyPressEvent(event)

    def done(self, result: int) -> None:
        self._recording = False
        self._current_trial = None
        self._fixation_timer.stop()
        self._feedback_timer.stop()
        self._timeout_timer.stop()
        super().done(result)
