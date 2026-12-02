"""Full-screen nine-point calibration and independent validation wizard."""

from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..calibration import (
    CalibrationResult,
    CalibrationSample,
    calibration_summary,
    train_calibration,
)
from ..models import GazeSample
from .theme import ACCENT, DANGER, MUTED, TEXT
from .widgets import Banner, Card, Pill, button, label

TRAIN_TARGETS = [
    (0.10, 0.10),
    (0.50, 0.10),
    (0.90, 0.10),
    (0.10, 0.50),
    (0.50, 0.50),
    (0.90, 0.50),
    (0.10, 0.90),
    (0.50, 0.90),
    (0.90, 0.90),
]
VALIDATION_TARGETS = [
    (0.25, 0.25),
    (0.75, 0.25),
    (0.25, 0.75),
    (0.75, 0.75),
]
TRAIN_WARMUP_S = 0.45
TRAIN_COLLECT_S = 1.55
VALIDATION_WARMUP_S = 0.35
VALIDATION_COLLECT_S = 1.15
POINT_PAUSE_MS = 260
MIN_ACCEPTED_SAMPLES = 5
MIN_SAMPLE_QUALITY = 0.25


class CalibrationCanvas(QWidget):
    """Paints the fixation target, progress and minimal HUD."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.stage_title = "Calibração"
        self.point_label = ""
        self.target_x = 0.5
        self.target_y = 0.5
        self.phase = "settle"
        self.progress = 0.0
        self.face_visible = False
        self.face_quality = 0.0
        self.accepted = 0
        self.provider_status = "Abrindo webcam…"
        self.notice = ""
        self.error = False
        self.setAutoFillBackground(False)

    def set_point(
        self,
        stage_title: str,
        point_label: str,
        target: tuple[float, float],
        *,
        notice: str = "",
    ) -> None:
        self.stage_title = stage_title
        self.point_label = point_label
        self.target_x, self.target_y = target
        self.phase = "settle"
        self.progress = 0.0
        self.accepted = 0
        self.notice = notice
        self.error = False
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#050A12"))

        # Subtle reference grid to make the screen frame visible.
        painter.setPen(QPen(QColor(21, 38, 58, 90), 1))
        step = 80
        for x in range(0, self.width(), step):
            painter.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), step):
            painter.drawLine(0, y, self.width(), y)

        target_x = self.width() * self.target_x
        target_y = self.height() * self.target_y

        # Minimal top HUD, kept within the outermost 30 px so it does not
        # overlap the 10%-margin fixation points.
        font = QFont(self.font())
        font.setPointSize(9)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(MUTED))
        painter.drawText(
            QRectF(26, 10, 320, 20),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"GazeEconomics · {self.stage_title}",
        )

        font.setPointSize(11)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(TEXT))
        painter.drawText(
            QRectF(0, 8, self.width(), 24),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            self.point_label,
        )

        # Face/quality pill in the top-right.
        face_color = QColor(ACCENT if self.face_visible else DANGER)
        face_text = "Rosto visível" if self.face_visible else "Rosto não visível"
        if self.face_visible:
            face_text += f" · {self.face_quality * 100:.0f}%"
        pill_width = 230
        pill_rect = QRectF(self.width() - pill_width - 26, 8, pill_width, 24)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(12, 26, 43, 220))
        painter.drawRoundedRect(pill_rect, 9, 9)
        painter.setBrush(face_color)
        painter.drawEllipse(QPointF(pill_rect.left() + 13, pill_rect.center().y()), 3.5, 3.5)
        painter.setPen(QColor(TEXT if self.face_visible else "#FCA5A5"))
        painter.drawText(
            pill_rect.adjusted(22, 0, -8, 0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            face_text,
        )

        # Fixation target: halo, outer ring, progress arc and central dot.
        center = QPointF(target_x, target_y)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(45, 212, 191, 28))
        painter.drawEllipse(center, 33, 33)
        painter.setBrush(QColor(45, 212, 191, 18))
        painter.drawEllipse(center, 23, 23)
        painter.setPen(QPen(QColor(ACCENT), 2.0))
        painter.setBrush(QColor("#07101D"))
        painter.drawEllipse(center, 11, 11)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(ACCENT))
        painter.drawEllipse(center, 3.2, 3.2)

        if self.phase == "collect":
            painter.setPen(
                QPen(QColor(ACCENT), 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            )
            rect = QRectF(center.x() - 25, center.y() - 25, 50, 50)
            painter.drawArc(rect, 90 * 16, -int(360 * 16 * max(0.0, min(1.0, self.progress))))

        # Minimal bottom HUD; the 10%-margin targets remain untouched.
        font.setPointSize(9)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        painter.setPen(QColor(DANGER if self.error else MUTED))
        if self.notice:
            bottom_text = self.notice
        elif self.phase == "collect":
            bottom_text = (
                f"Olhe para o ponto · amostras aceitas: {self.accepted} · "
                "Esc cancela · nenhuma imagem é gravada"
            )
        elif self.phase == "settle":
            bottom_text = "Olhe para o ponto · estabilizando câmera e pose"
        else:
            bottom_text = "Aguarde…"
        painter.drawText(
            QRectF(0, self.height() - 24, self.width(), 18),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            bottom_text,
        )
        painter.end()


class CalibrationDialog(QDialog):
    def __init__(
        self,
        provider,
        screen_width: int,
        screen_height: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Calibração do olhar")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self._provider = provider
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.training_samples: list[CalibrationSample] = []
        self.validation_samples: list[CalibrationSample] = []
        self.calibration_result: CalibrationResult | None = None
        self._stage = "intro"
        self._point_index = 0
        self._attempt = 0
        self._current_target = (0.5, 0.5)
        self._collect_started = 0.0
        self._warmup = TRAIN_WARMUP_S
        self._collection_s = TRAIN_COLLECT_S
        self._face_visible = False
        self._last_quality = 0.0
        self._provider_status = "Iniciando…"
        self._provider_error = ""
        self._point_accepted = 0
        self._collecting = False
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._build_ui()
        self._connect_provider()

    # ------------------------------------------------------------------- UI

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        root.addWidget(self.stack)

        # Intro page.
        intro_page = QWidget()
        intro_layout = QVBoxLayout(intro_page)
        intro_layout.setContentsMargins(28, 28, 28, 28)
        intro_layout.addStretch(1)
        intro_card = Card()
        intro_card.setMinimumWidth(560)
        intro_card.setMaximumWidth(660)
        intro_card.body.setSpacing(13)
        title = label("Calibração do olhar", "pageTitle")
        intro_card.body.addWidget(title)
        intro_card.body.addWidget(
            label(
                "Olhe para cada um dos nove pontos enquanto a webcam coleta "
                "características dos olhos e da cabeça. Nenhuma imagem é gravada.",
                "muted",
                word_wrap=True,
            )
        )
        steps = QVBoxLayout()
        steps.setSpacing(6)
        for index, text in enumerate(
            [
                "Sente-se a uma distância confortável e mantenha o rosto enquadrado.",
                "Olhe para o ponto central de cada posição, sem mover a cabeça de forma brusca.",
                "Depois, quatro pontos adicionais medem o erro em dados não usados no treino.",
            ],
            start=1,
        ):
            row = QHBoxLayout()
            number = label(str(index), "small")
            number.setFixedWidth(20)
            number.setAlignment(Qt.AlignmentFlag.AlignTop)
            row.addWidget(number)
            row.addWidget(label(text, "muted", word_wrap=True), 1)
            steps.addLayout(row)
        intro_card.body.addLayout(steps)
        self.intro_status = Pill("Aguardando câmera…", "neutral")
        self.intro_face = Pill("Rosto não detectado", "warn")
        status_row = QHBoxLayout()
        status_row.addWidget(self.intro_status)
        status_row.addWidget(self.intro_face)
        status_row.addStretch(1)
        intro_card.body.addLayout(status_row)
        self.intro_error = label("", "danger", word_wrap=True)
        self.intro_error.hide()
        intro_card.body.addWidget(self.intro_error)
        self.start_button = button("Começar calibração", "primary")
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self._begin_training)
        cancel_intro = button("Cancelar", "ghost")
        cancel_intro.clicked.connect(self.reject)
        actions = QHBoxLayout()
        actions.addWidget(cancel_intro)
        actions.addStretch(1)
        actions.addWidget(self.start_button)
        intro_card.body.addLayout(actions)
        center = QHBoxLayout()
        center.addStretch(1)
        center.addWidget(intro_card, 1)
        center.addStretch(1)
        intro_layout.addLayout(center, 2)
        footer = label(
            "Dica: use iluminação frontal e evite contraluz. A calibração leva cerca de 30 segundos.",
            "small",
            alignment=Qt.AlignmentFlag.AlignHCenter,
        )
        intro_layout.addWidget(footer)
        intro_layout.addStretch(1)
        self.stack.addWidget(intro_page)
        self.intro_page = intro_page

        # Running canvas.
        self.canvas = CalibrationCanvas()
        self.stack.addWidget(self.canvas)

        # Result page.
        result_page = QWidget()
        result_layout = QVBoxLayout(result_page)
        result_layout.setContentsMargins(28, 28, 28, 28)
        result_layout.addStretch(1)
        self.result_card = Card()
        self.result_card.setMinimumWidth(620)
        self.result_card.setMaximumWidth(760)
        self.result_card.body.setSpacing(12)
        self.result_title = label("Calibração concluída", "pageTitle")
        self.result_subtitle = label("", "muted", word_wrap=True)
        self.result_metrics = QGridLayout()
        self.result_metrics.setHorizontalSpacing(16)
        self.result_metrics.setVerticalSpacing(10)
        self.result_warning = Banner("", "warning")
        self.result_warning.hide()
        self.result_card.body.addWidget(self.result_title)
        self.result_card.body.addWidget(self.result_subtitle)
        self.result_card.body.addLayout(self.result_metrics)
        self.result_card.body.addWidget(self.result_warning)
        self.result_card.body.addWidget(
            label(
                "Métrica estimada em um MVP de webcam. Não representa precisão "
                "clínica ou de um eye tracker dedicado.",
                "small",
                word_wrap=True,
            )
        )
        repeat_button = button("Refazer calibração", "secondary")
        repeat_button.clicked.connect(self._restart)
        discard_button = button("Descartar", "ghost")
        discard_button.clicked.connect(self.reject)
        self.save_button = button("Salvar e usar", "primary")
        self.save_button.clicked.connect(self.accept)
        actions = QHBoxLayout()
        actions.addWidget(discard_button)
        actions.addWidget(repeat_button)
        actions.addStretch(1)
        actions.addWidget(self.save_button)
        self.result_card.body.addLayout(actions)
        center = QHBoxLayout()
        center.addStretch(1)
        center.addWidget(self.result_card, 1)
        center.addStretch(1)
        result_layout.addLayout(center, 2)
        result_layout.addStretch(1)
        self.stack.addWidget(result_page)
        self.result_page = result_page

    def _connect_provider(self) -> None:
        self._provider.sample_ready.connect(self._on_sample)
        self._provider.status_changed.connect(self._on_status)
        self._provider.error.connect(self._on_provider_error)

    # -------------------------------------------------------------- lifecycle

    def run(self) -> int:
        self.showFullScreen()
        return self.exec()

    def _on_status(self, text: str) -> None:
        self._provider_status = text
        if self.stack.currentWidget() is self.intro_page:
            self.intro_status.update_status(text, "info")
        else:
            self.canvas.provider_status = text
            self.canvas.update()

    def _on_provider_error(self, message: str) -> None:
        self._provider_error = message
        self._timer.stop()
        self.intro_error.setText(message)
        self.intro_error.show()
        self.start_button.setEnabled(False)
        if self._stage not in ("intro", "result"):
            self._show_error(message)

    def _on_sample(self, sample: GazeSample) -> None:
        self._face_visible = bool(sample.face_visible and sample.features is not None)
        quality = sample.raw_quality if sample.raw_quality is not None else sample.quality
        self._last_quality = float(quality or 0.0)
        if self.stack.currentWidget() is self.intro_page:
            self.intro_face.update_status(
                "Rosto detectado" if self._face_visible else "Rosto não detectado",
                "good" if self._face_visible else "warn",
            )
            self.start_button.setEnabled(self._face_visible and not self._provider_error)
            return
        self.canvas.face_visible = self._face_visible
        self.canvas.face_quality = self._last_quality
        self.canvas.provider_status = self._provider_status
        if (
            self._collecting
            and self._stage in ("train", "validation")
            and self._face_visible
            and sample.features
        ):
            elapsed = sample.t - self._collect_started
            if (
                self._warmup <= elapsed <= self._warmup + self._collection_s
                and quality >= MIN_SAMPLE_QUALITY
            ):
                target_x, target_y = self._current_target
                split = "train" if self._stage == "train" else "validation"
                point_index = (
                    self._point_index
                    if self._stage == "train"
                    else len(TRAIN_TARGETS) + self._point_index
                )
                record = CalibrationSample(
                    features=tuple(float(v) for v in sample.features),
                    target_x=target_x,
                    target_y=target_y,
                    quality=float(quality),
                    point_index=point_index,
                    timestamp=float(sample.t),
                    split=split,
                )
                if split == "train":
                    self.training_samples.append(record)
                else:
                    self.validation_samples.append(record)
                self._point_accepted += 1
        self.canvas.accepted = self._point_accepted
        self.canvas.update()

    def _begin_training(self) -> None:
        if not self._face_visible:
            return
        self._stage = "train"
        self._point_index = 0
        self._attempt = 0
        self._start_current_point()

    def _start_current_point(self) -> None:
        if self._stage not in ("train", "validation"):
            return
        if self._stage == "train":
            if self._point_index >= len(TRAIN_TARGETS):
                self._stage = "validation"
                self._point_index = 0
                self._attempt = 0
                self._start_current_point()
                return
            self._current_target = TRAIN_TARGETS[self._point_index]
            self._warmup = TRAIN_WARMUP_S
            self._collection_s = TRAIN_COLLECT_S
            self.canvas.set_point(
                "Calibração · treino",
                f"Ponto {self._point_index + 1} de {len(TRAIN_TARGETS)}",
                self._current_target,
            )
        elif self._stage == "validation":
            if self._point_index >= len(VALIDATION_TARGETS):
                self._finish()
                return
            self._current_target = VALIDATION_TARGETS[self._point_index]
            self._warmup = VALIDATION_WARMUP_S
            self._collection_s = VALIDATION_COLLECT_S
            self.canvas.set_point(
                "Validação · não usada no treino",
                f"Validação {self._point_index + 1} de {len(VALIDATION_TARGETS)}",
                self._current_target,
                notice="Estes pontos medem o erro; eles não treinam o modelo.",
            )
        self._point_accepted = 0
        self._timer.start()
        self.stack.setCurrentWidget(self.canvas)
        self._collect_started = time.monotonic()
        self._collecting = True
        self.canvas.phase = "settle"
        self.canvas.face_visible = self._face_visible
        self.canvas.face_quality = self._last_quality
        self.canvas.accepted = 0
        self.canvas.update()

    def _tick(self) -> None:
        elapsed = time.monotonic() - self._collect_started
        if elapsed < self._warmup:
            self.canvas.phase = "settle"
            self.canvas.progress = 0.0
            self.canvas.update()
            return
        collecting = elapsed - self._warmup
        self.canvas.phase = "collect"
        self.canvas.progress = collecting / max(1e-6, self._collection_s)
        self.canvas.face_visible = self._face_visible
        self.canvas.face_quality = self._last_quality
        self.canvas.accepted = self._point_accepted
        self.canvas.update()
        if collecting >= self._collection_s:
            self._finish_current_point()

    def _finish_current_point(self) -> None:
        self._collecting = False
        self._timer.stop()
        if self._point_accepted < MIN_ACCEPTED_SAMPLES and self._attempt < 1:
            self._attempt += 1
            self.canvas.notice = (
                "Poucas amostras válidas. Repetindo este ponto…"
                if self._face_visible
                else "Rosto não visível. Repetindo este ponto…"
            )
            self.canvas.error = True
            self.canvas.update()
            QTimer.singleShot(700, self._start_current_point)
            return
        if self._point_accepted < MIN_ACCEPTED_SAMPLES:
            self._show_error(
                "Ponto sem amostras suficientes. Ajuste a iluminação e refaça a calibração."
            )
            return
        self._attempt = 0
        self._point_index += 1
        self._stage_label_pause()

    def _stage_label_pause(self) -> None:
        self.canvas.phase = "wait"
        self.canvas.notice = ""
        self.canvas.update()
        QTimer.singleShot(POINT_PAUSE_MS, self._start_current_point)

    def _finish(self) -> None:
        self._stage = "training"
        self._timer.stop()
        self.canvas.phase = "wait"
        self.canvas.notice = "Treinando o modelo Ridge…"
        self.canvas.update()
        try:
            result = train_calibration(
                self.training_samples,
                self.validation_samples,
                screen_width=self.screen_width,
                screen_height=self.screen_height,
            )
        except ValueError as exc:
            self._show_error(str(exc))
            return
        except Exception as exc:
            self._show_error(f"Falha ao treinar a calibração: {exc}")
            return
        self.calibration_result = result
        self._stage = "result"
        self._populate_result(result)
        self.stack.setCurrentWidget(self.result_page)

    def _populate_result(self, result: CalibrationResult) -> None:
        metrics = result.metrics
        self.result_title.setText(
            "Calibração concluída" if metrics.label != "limitada" else "Calibração com limitações"
        )
        self.result_subtitle.setText(
            "O modelo Ridge foi treinado com os nove pontos. " + calibration_summary(metrics)
        )
        while self.result_metrics.count():
            item = self.result_metrics.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        entries = [
            (
                "Erro mediano",
                f"{metrics.median_px:.0f} px",
                f"{metrics.diag_fraction * 100:.1f}% da diagonal",
            ),
            ("Erro médio (MAE)", f"{metrics.mae_px:.0f} px", "distância euclidiana"),
            ("Erro P90", f"{metrics.p90_px:.0f} px", "90% das amostras abaixo"),
            ("Amostras", f"{result.train_count} treino", f"{metrics.n} na validação"),
        ]
        for index, (title, value, subtitle) in enumerate(entries):
            box = Card(soft=True)
            box.body.setContentsMargins(12, 9, 12, 9)
            box.body.setSpacing(1)
            box.body.addWidget(label(title.upper(), "small"))
            box.body.addWidget(label(value, "metricSmall"))
            box.body.addWidget(label(subtitle, "small"))
            self.result_metrics.addWidget(box, 0, index)
        if metrics.kind != "independent":
            self.result_warning.setText(
                "A validação independente não teve amostras suficientes. O erro exibido "
                "vem de validação cruzada por ponto e deve ser interpretado com cautela."
            )
            self.result_warning.show()
        elif metrics.label == "limitada":
            self.result_warning.setText(
                "Erro de validação alto. A atenção estimada pode ser imprecisa; "
                "melhore a iluminação, mantenha a cabeça estável e recalibre."
            )
            self.result_warning.show()
        else:
            self.result_warning.hide()
        self.save_button.setEnabled(
            result.validation_count > 0 or metrics.kind == "cross_validation"
        )

    def _restart(self) -> None:
        self._collecting = False
        self._timer.stop()
        self.training_samples.clear()
        self.validation_samples.clear()
        self.calibration_result = None
        self._stage = "intro"
        self._point_index = 0
        self._attempt = 0
        self._point_accepted = 0
        self.intro_status.update_status(self._provider_status, "info")
        self.intro_face.update_status(
            "Rosto detectado" if self._face_visible else "Rosto não detectado",
            "good" if self._face_visible else "warn",
        )
        self.start_button.setEnabled(self._face_visible and not bool(self._provider_error))
        self.stack.setCurrentWidget(self.intro_page)

    def _show_error(self, message: str) -> None:
        self._stage = "error"
        self._timer.stop()
        QMessageBox.warning(self, "Calibração", message)
        self._restart()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            if self._stage in ("train", "validation"):
                answer = QMessageBox.question(
                    self,
                    "Cancelar calibração",
                    "Cancelar a calibração em andamento? As amostras coletadas serão descartadas.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            self.reject()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._stage = "closed"
        self._collecting = False
        self._timer.stop()
        super().done(result)
