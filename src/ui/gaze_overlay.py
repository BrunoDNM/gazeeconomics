"""Full-screen gaze marker test mode.  The real cursor is never moved."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

from ..calibration import CalibrationMetrics, CalibrationResult, calibration_summary
from ..models import GazeSample, quality_label
from .theme import ACCENT, AMBER, DANGER, MUTED
from .widgets import Banner, CameraPreview, Card, Pill, button, label


class GazeMarkerLayer(QWidget):
    """Transparent layer above the HUD so the marker is visible anywhere."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.gaze: tuple[float, float] | None = None
        self.quality = 0.0
        self.face_visible = False
        self.has_received = False
        self.has_error = False

    def set_state(
        self,
        *,
        gaze: tuple[float, float] | None,
        quality: float,
        face_visible: bool,
        has_received: bool,
        has_error: bool,
    ) -> None:
        self.gaze = gaze
        self.quality = quality
        self.face_visible = face_visible
        self.has_received = has_received
        self.has_error = has_error
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.gaze is not None and self.face_visible:
            x = self.gaze[0] * self.width()
            y = self.gaze[1] * self.height()
            if self.quality >= 0.65:
                color = QColor(ACCENT)
            elif self.quality >= 0.4:
                color = QColor(AMBER)
            else:
                color = QColor(DANGER)
            glow = QRadialGradient(QPointF(x, y), 58)
            glow.setColorAt(0.0, QColor(color.red(), color.green(), color.blue(), 125))
            glow.setColorAt(0.45, QColor(color.red(), color.green(), color.blue(), 35))
            glow.setColorAt(1.0, QColor(color.red(), color.green(), color.blue(), 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(glow)
            painter.drawEllipse(QPointF(x, y), 58, 58)
            painter.setPen(QPen(color, 2.4))
            painter.setBrush(QColor(5, 12, 22, 185))
            painter.drawEllipse(QPointF(x, y), 16, 16)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(QPointF(x, y), 4.6, 4.6)
            painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 95), 1))
            painter.drawLine(int(x - 28), int(y), int(x - 20), int(y))
            painter.drawLine(int(x + 20), int(y), int(x + 28), int(y))
            painter.drawLine(int(x), int(y - 28), int(x), int(y - 20))
            painter.drawLine(int(x), int(y + 20), int(x), int(y + 28))
        elif self.has_received and not self.face_visible:
            painter.setPen(QColor(MUTED))
            font = painter.font()
            font.setPointSize(15)
            painter.setFont(font)
            painter.drawText(
                QRectF(0, self.height() * 0.45, self.width(), 40),
                Qt.AlignmentFlag.AlignCenter,
                "Rosto não visível — estimativas pausadas",
            )
        elif not self.has_received and not self.has_error:
            painter.setPen(QColor(MUTED))
            font = painter.font()
            font.setPointSize(13)
            painter.setFont(font)
            painter.drawText(
                QRectF(0, self.height() * 0.45, self.width(), 40),
                Qt.AlignmentFlag.AlignCenter,
                "Preparando o rastreamento…",
            )
        elif self.face_visible and self.gaze is None:
            painter.setPen(QColor(AMBER))
            font = painter.font()
            font.setPointSize(13)
            painter.setFont(font)
            painter.drawText(
                QRectF(0, self.height() * 0.45, self.width(), 40),
                Qt.AlignmentFlag.AlignCenter,
                "Qualidade insuficiente — estimativa pausada",
            )
        painter.end()


class GazeTestOverlay(QDialog):
    def __init__(
        self,
        provider,
        *,
        calibration: CalibrationResult | CalibrationMetrics | None,
        screen_geometry,
        is_synthetic: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Teste de olhar — GazeEconomics")
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setGeometry(screen_geometry)
        self._provider = provider
        self._is_synthetic = is_synthetic
        metrics = calibration.metrics if isinstance(calibration, CalibrationResult) else calibration
        self._metrics = metrics
        self._gaze: tuple[float, float] | None = None
        self._quality = 0.0
        self._face_visible = False
        self._has_received_sample = False
        self._status_text = "Iniciando rastreamento…"
        self._error_text = ""
        self._build_ui()
        self.marker = GazeMarkerLayer(self)
        self.marker.setGeometry(self.rect())
        self.marker.raise_()
        self._connect_provider()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        header = QHBoxLayout()
        header.setSpacing(10)
        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        title_box.addWidget(label("Teste de olhar", "pageTitle"))
        title_box.addWidget(
            label(
                "Marcador estimado em tela cheia · o cursor real não é movido",
                "muted",
            )
        )
        header.addLayout(title_box)
        header.addStretch(1)
        if self._is_synthetic:
            demo_pill = Pill("DADOS SINTÉTICOS", "demo")
            header.addWidget(demo_pill)
        self.quality_pill = Pill("Aguardando…", "neutral")
        header.addWidget(self.quality_pill)
        stop_button = button("Parar rastreamento (Esc)", "primary")
        stop_button.clicked.connect(self.reject)
        header.addWidget(stop_button)
        root.addLayout(header)

        self.error_banner = Banner("", "warning")
        self.error_banner.hide()
        root.addWidget(self.error_banner)

        root.addStretch(1)

        footer = QHBoxLayout()
        footer.setSpacing(14)
        self.preview = CameraPreview()
        self.preview.setFixedSize(280, 190)
        if self._is_synthetic:
            self.preview.set_placeholder("Demonstração sem webcam\nolhar simulado pelo mouse")
        footer.addWidget(self.preview, alignment=Qt.AlignmentFlag.AlignBottom)

        info_card = Card()
        info_card.setMaximumWidth(520)
        info_card.body.setSpacing(7)
        info_header = QHBoxLayout()
        info_header.addWidget(label("Estado do rastreamento", "cardTitle"))
        info_header.addStretch(1)
        self.face_pill = Pill("Procurando rosto…", "warn")
        info_header.addWidget(self.face_pill)
        info_card.body.addLayout(info_header)
        self.status_label = label(self._status_text, "muted", word_wrap=True)
        info_card.body.addWidget(self.status_label)
        coords_row = QHBoxLayout()
        self.coords_label = label("Coordenadas: —", "mono")
        self.face_quality_label = label("Qualidade da imagem: —", "mono")
        coords_row.addWidget(self.coords_label)
        coords_row.addStretch(1)
        coords_row.addWidget(self.face_quality_label)
        info_card.body.addLayout(coords_row)
        if self._metrics is not None:
            info_card.body.addWidget(
                label(
                    f"Calibração: {calibration_summary(self._metrics)}",
                    "small",
                    word_wrap=True,
                )
            )
        else:
            info_card.body.addWidget(
                label("Nenhuma métrica de validação disponível.", "small", word_wrap=True)
            )
        info_card.body.addWidget(
            label(
                "O marcador some quando o rosto não é detectado. "
                "A qualidade é um indicador heurístico, não uma garantia de precisão.",
                "small",
                word_wrap=True,
            )
        )
        footer.addWidget(info_card, 1)
        root.addLayout(footer)

    def _connect_provider(self) -> None:
        self._provider.sample_ready.connect(self._on_sample)
        self._provider.frame_ready.connect(self._on_frame)
        self._provider.status_changed.connect(self._on_status)
        self._provider.error.connect(self._on_error)

    def run(self) -> int:
        self.showFullScreen()
        return self.exec()

    def _on_frame(self, frame) -> None:
        self.preview.set_frame(frame)

    def _on_sample(self, sample: GazeSample) -> None:
        self._has_received_sample = True
        self._face_visible = bool(sample.face_visible)
        self._quality = float(sample.quality)
        if sample.face_visible and sample.x is not None and sample.y is not None:
            self._gaze = (float(sample.x), float(sample.y))
        else:
            self._gaze = None
        self._update_marker()
        self.preview.set_face_visible(self._face_visible)
        self.quality_pill.update_status(
            f"Qualidade {sample.quality * 100:.0f}% · {quality_label(sample.quality)}",
            "good" if sample.quality >= 0.65 else ("warn" if sample.quality >= 0.4 else "bad"),
        )
        self.face_pill.update_status(
            "Rosto visível" if self._face_visible else "Rosto não visível",
            "good" if self._face_visible else "bad",
        )
        if sample.face_visible and sample.raw_quality is not None:
            self.face_quality_label.setText(f"Qualidade da imagem: {sample.raw_quality * 100:.0f}%")
        else:
            self.face_quality_label.setText("Qualidade da imagem: —")
        if self._gaze:
            self.coords_label.setText(
                f"X: {self._gaze[0] * 100:.1f}%   Y: {self._gaze[1] * 100:.1f}%"
            )
        else:
            self.coords_label.setText("Coordenadas: —")
        self.update()

    def _on_status(self, text: str) -> None:
        self._status_text = text
        self.status_label.setText(text)

    def _on_error(self, message: str) -> None:
        self._error_text = message
        self._gaze = None
        self._update_marker()
        self.error_banner.setText(message)
        self.error_banner.show()
        self.quality_pill.update_status("Rastreamento indisponível", "bad")
        self.preview.set_placeholder("Câmera indisponível\nuse o modo demonstração")
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        gradient = QLinearGradient(0, 0, self.width(), self.height())
        gradient.setColorAt(0.0, QColor("#050C17"))
        gradient.setColorAt(0.55, QColor("#071422"))
        gradient.setColorAt(1.0, QColor("#081827"))
        painter.fillRect(self.rect(), gradient)

        painter.setPen(QPen(QColor(30, 55, 82, 55), 1))
        spacing = 72
        for x in range(0, self.width(), spacing):
            painter.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), spacing):
            painter.drawLine(0, y, self.width(), y)

        # Faint screen-corner guides.
        painter.setPen(QPen(QColor(45, 212, 191, 40), 1.2))
        margin = 18
        length = 26
        for x, y, dx, dy in (
            (margin, margin, 1, 1),
            (self.width() - margin, margin, -1, 1),
            (margin, self.height() - margin, 1, -1),
            (self.width() - margin, self.height() - margin, -1, -1),
        ):
            painter.drawLine(x, y, x + dx * length, y)
            painter.drawLine(x, y, x, y + dy * length)

        if self._is_synthetic:
            painter.setPen(QColor(251, 146, 60, 70))
            font = painter.font()
            font.setPointSize(11)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(
                QRectF(0, self.height() * 0.5 + 60, self.width(), 30),
                Qt.AlignmentFlag.AlignCenter,
                "DADOS SINTÉTICOS · OLHAR = POSIÇÃO DO MOUSE · SEM WEBCAM",
            )
        painter.end()

    def _update_marker(self) -> None:
        self.marker.set_state(
            gaze=self._gaze,
            quality=self._quality,
            face_visible=self._face_visible,
            has_received=self._has_received_sample,
            has_error=bool(self._error_text),
        )

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "marker"):
            self.marker.setGeometry(self.rect())
            self.marker.raise_()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
            return
        super().keyPressEvent(event)
