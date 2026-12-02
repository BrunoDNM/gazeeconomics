"""Small reusable Qt widgets and helpers."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .theme import ACCENT, BORDER, MUTED, TEXT


def label(
    text: str = "",
    role: str | None = None,
    *,
    word_wrap: bool = False,
    alignment: Qt.AlignmentFlag | None = None,
) -> QLabel:
    widget = QLabel(text)
    if role:
        widget.setProperty("role", role)
    widget.setWordWrap(word_wrap)
    if alignment is not None:
        widget.setAlignment(alignment)
    widget.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
    return widget


def button(text: str, kind: str = "secondary", *, parent: QWidget | None = None) -> QPushButton:
    widget = QPushButton(text, parent)
    widget.setProperty("button", kind)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    return widget


def repolish(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


class Card(QFrame):
    def __init__(self, parent: QWidget | None = None, *, soft: bool = False) -> None:
        super().__init__(parent)
        self.setProperty("softCard" if soft else "card", True)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(20, 18, 20, 18)
        self.body.setSpacing(10)


class Pill(QLabel):
    def __init__(
        self, text: str = "", tone: str = "neutral", parent: QWidget | None = None
    ) -> None:
        super().__init__(text, parent)
        self.setProperty("pill", True)
        self.set_tone(tone)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def set_tone(self, tone: str) -> None:
        self.setProperty("tone", tone)
        repolish(self)

    def update_status(self, text: str, tone: str) -> None:
        self.setText(text)
        self.set_tone(tone)


class Banner(QLabel):
    def __init__(self, text: str, kind: str = "info", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setProperty("banner", kind)
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)


class MetricTile(QFrame):
    def __init__(
        self,
        title: str,
        value: str = "—",
        subtitle: str = "",
        *,
        tone: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("softCard", True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 13, 15, 13)
        layout.setSpacing(3)
        self.title_label = label(title.upper(), "small")
        font = self.title_label.font()
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.7)
        self.title_label.setFont(font)
        self.value_label = label(value, "metricSmall")
        self.subtitle_label = label(subtitle, "small", word_wrap=True)
        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.subtitle_label)
        if tone:
            self.value_label.setStyleSheet(f"color: {tone};")

    def set_value(self, value: str, subtitle: str | None = None, color: str | None = None) -> None:
        self.value_label.setText(value)
        if subtitle is not None:
            self.subtitle_label.setText(subtitle)
        if color:
            self.value_label.setStyleSheet(f"color: {color};")


class BrandMark(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(42, 42)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(1, 1, self.width() - 2, self.height() - 2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(13, 148, 136, 55))
        painter.drawEllipse(rect)
        painter.setPen(QPen(QColor(ACCENT), 1.7))
        path = QPainterPath()
        path.moveTo(9, 21)
        path.cubicTo(14, 12, 28, 12, 33, 21)
        path.cubicTo(28, 30, 14, 30, 9, 21)
        painter.drawPath(path)
        painter.setBrush(QColor(ACCENT))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(21, 21), 4.3, 4.3)
        painter.end()


class CalibrationDiagram(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(150, 108)
        self.setMaximumHeight(112)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = min(self.width() - 10, 170)
        height = 95
        x0 = (self.width() - width) / 2
        y0 = (self.height() - height) / 2
        screen = QRectF(x0, y0, width, height)
        painter.setPen(QPen(QColor(BORDER), 1))
        painter.setBrush(QColor(8, 18, 32))
        painter.drawRoundedRect(screen, 6, 6)
        for x_fraction in (0.12, 0.5, 0.88):
            for y_fraction in (0.14, 0.5, 0.86):
                point = QPointF(x0 + width * x_fraction, y0 + height * y_fraction)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(45, 212, 191, 38))
                painter.drawEllipse(point, 8, 8)
                painter.setBrush(QColor(ACCENT))
                painter.drawEllipse(point, 2.8, 2.8)
        painter.end()


class CameraPreview(QWidget):
    """Rounded preview of the mirrored webcam image (never saved)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(220, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: QImage | None = None
        self._placeholder = "Câmera inativa"
        self._face_visible = False

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(300, 200)

    def set_frame(self, frame: np.ndarray) -> None:
        if frame is None or frame.size == 0:
            self.clear()
            return
        height, width = frame.shape[:2]
        bytes_per_line = int(frame.strides[0])
        image = QImage(
            frame.data, width, height, bytes_per_line, QImage.Format.Format_BGR888
        ).copy()
        self._image = image
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self._image = None
        self.update()

    def set_face_visible(self, visible: bool) -> None:
        self._face_visible = visible
        self.update()

    def clear(self) -> None:
        self._image = None
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(bounds, 12, 12)
        painter.setClipPath(path)
        painter.fillPath(path, QColor("#050B14"))
        if self._image is not None:
            image_size = self._image.size()
            scale = max(bounds.width() / image_size.width(), bounds.height() / image_size.height())
            target = QRectF(
                bounds.center().x() - image_size.width() * scale / 2,
                bounds.center().y() - image_size.height() * scale / 2,
                image_size.width() * scale,
                image_size.height() * scale,
            )
            painter.drawImage(target, self._image)
            painter.fillRect(
                QRectF(bounds.left(), bounds.bottom() - 34, bounds.width(), 34),
                QColor(4, 10, 18, 155),
            )
            painter.setPen(QColor(TEXT))
            font = painter.font()
            font.setPointSize(9)
            painter.setFont(font)
            painter.drawText(
                QRectF(bounds.left() + 12, bounds.bottom() - 29, bounds.width() - 24, 24),
                Qt.AlignmentFlag.AlignVCenter,
                "Rosto detectado" if self._face_visible else "Procurando rosto…",
            )
        else:
            painter.setPen(QColor(MUTED))
            font = painter.font()
            font.setPointSize(10)
            painter.setFont(font)
            painter.drawText(bounds, Qt.AlignmentFlag.AlignCenter, self._placeholder)
            painter.setBrush(QColor(ACCENT if self._face_visible else MUTED))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(bounds.center().x(), bounds.center().y() + 22), 3, 3)
        painter.end()


class Divider(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(1)
        self.setStyleSheet(f"background-color: {BORDER};")


def horizontal_row(*widgets: QWidget, spacing: int = 10) -> QWidget:
    container = QWidget()
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(spacing)
    for widget in widgets:
        layout.addWidget(widget)
    return container


def clear_layout(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        child_layout = item.layout()
        if widget is not None:
            widget.deleteLater()
        elif child_layout is not None:
            clear_layout(child_layout)


def format_seconds(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.2f}".replace(".", ",") + " s"


def percent(value: float | None, decimals: int = 0) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.{decimals}f}%".replace(".", ",")


def set_quality_pill(pill: Pill, quality: float | None, prefix: str = "Qualidade") -> None:
    if quality is None:
        pill.update_status(f"{prefix} —", "neutral")
        return
    if quality >= 0.65:
        tone, text = "good", "boa"
    elif quality >= 0.4:
        tone, text = "warn", "moderada"
    else:
        tone, text = "bad", "baixa"
    pill.update_status(f"{prefix} {quality * 100:.0f}% · {text}", tone)
