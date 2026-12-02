"""Application colors and Qt stylesheet."""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QApplication

BG = "#07101D"
BG_ELEVATED = "#0B1728"
SIDEBAR = "#081321"
CARD = "#0F1C2E"
CARD_SOFT = "#12233A"
BORDER = "#1E3350"
TEXT = "#E8F0F9"
MUTED = "#8FA3BC"
ACCENT = "#2DD4BF"
ACCENT_DARK = "#0D9488"
BLUE = "#60A5FA"
AMBER = "#FBBF24"
DANGER = "#F87171"
SYNTHETIC = "#FB923C"

QSS = f"""
* {{
    outline: none;
}}
QMainWindow, QDialog {{
    background-color: {BG};
}}
QWidget {{
    color: {TEXT};
    font-size: 13px;
}}
QToolTip {{
    background-color: {CARD};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 6px 8px;
    border-radius: 6px;
}}
QFrame[card="true"] {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
}}
QFrame[softCard="true"] {{
    background-color: {CARD_SOFT};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QFrame#sidebar {{
    background-color: {SIDEBAR};
    border-right: 1px solid {BORDER};
}}
QFrame#header {{
    background-color: {BG_ELEVATED};
    border-bottom: 1px solid {BORDER};
}}
QLabel[role="brand"] {{
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 1px;
}}
QLabel[role="pageTitle"] {{
    font-size: 25px;
    font-weight: 650;
}}
QLabel[role="sectionTitle"] {{
    font-size: 16px;
    font-weight: 650;
}}
QLabel[role="cardTitle"] {{
    font-size: 14px;
    font-weight: 600;
}}
QLabel[role="muted"] {{
    color: {MUTED};
}}
QLabel[role="small"] {{
    color: {MUTED};
    font-size: 11px;
}}
QLabel[role="metric"] {{
    font-size: 27px;
    font-weight: 700;
}}
QLabel[role="metricSmall"] {{
    font-size: 20px;
    font-weight: 650;
}}
QLabel[role="mono"] {{
    font-family: "SF Mono", "Menlo", "Consolas", monospace;
    color: {MUTED};
    font-size: 11px;
}}
QLabel[role="warning"] {{
    color: {AMBER};
}}
QLabel[role="danger"] {{
    color: {DANGER};
}}
QLabel[role="success"] {{
    color: {ACCENT};
}}
QLabel[role="synthetic"] {{
    color: {SYNTHETIC};
    font-weight: 700;
}}
QLabel[banner="synthetic"] {{
    background-color: rgba(251, 146, 60, 0.10);
    border: 1px solid rgba(251, 146, 60, 0.45);
    color: #FDBA74;
    border-radius: 8px;
    padding: 8px 12px;
    font-weight: 600;
}}
QLabel[banner="info"] {{
    background-color: rgba(45, 212, 191, 0.08);
    border: 1px solid rgba(45, 212, 191, 0.28);
    color: #99F6E4;
    border-radius: 8px;
    padding: 8px 12px;
}}
QLabel[banner="warning"] {{
    background-color: rgba(251, 191, 36, 0.08);
    border: 1px solid rgba(251, 191, 36, 0.30);
    color: #FDE68A;
    border-radius: 8px;
    padding: 8px 12px;
}}
QLabel[pill="true"] {{
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
    background-color: rgba(143, 163, 188, 0.12);
    color: {MUTED};
}}
QLabel[pill="true"][tone="good"] {{
    background-color: rgba(45, 212, 191, 0.13);
    color: #5EEAD4;
}}
QLabel[pill="true"][tone="warn"] {{
    background-color: rgba(251, 191, 36, 0.13);
    color: #FCD34D;
}}
QLabel[pill="true"][tone="bad"] {{
    background-color: rgba(248, 113, 113, 0.13);
    color: #FCA5A5;
}}
QLabel[pill="true"][tone="demo"] {{
    background-color: rgba(251, 146, 60, 0.14);
    color: #FDBA74;
}}
QLabel[pill="true"][tone="info"] {{
    background-color: rgba(96, 165, 250, 0.13);
    color: #93C5FD;
}}
QPushButton {{
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 600;
    border: 1px solid {BORDER};
    background-color: transparent;
    color: {TEXT};
}}
QPushButton:hover {{
    background-color: rgba(255, 255, 255, 0.05);
}}
QPushButton:pressed {{
    background-color: rgba(255, 255, 255, 0.08);
}}
QPushButton:disabled {{
    color: #52647A;
    border-color: #18283E;
    background-color: transparent;
}}
QPushButton[button="primary"] {{
    background-color: {ACCENT};
    border: 1px solid {ACCENT};
    color: #042F2E;
    padding: 9px 18px;
}}
QPushButton[button="primary"]:hover {{
    background-color: #5EEAD4;
    border-color: #5EEAD4;
}}
QPushButton[button="primary"]:pressed {{
    background-color: #14B8A6;
}}
QPushButton[button="danger"] {{
    color: #FCA5A5;
    border-color: rgba(248, 113, 113, 0.45);
}}
QPushButton[button="danger"]:hover {{
    background-color: rgba(248, 113, 113, 0.10);
}}
QPushButton[button="ghost"] {{
    border-color: transparent;
    color: {MUTED};
    padding: 6px 8px;
}}
QPushButton[button="ghost"]:hover {{
    color: {TEXT};
    background-color: rgba(255, 255, 255, 0.04);
}}
QPushButton[nav="true"] {{
    text-align: left;
    padding: 11px 14px;
    border: 1px solid transparent;
    border-radius: 9px;
    color: #9EB0C6;
    font-weight: 500;
    background: transparent;
}}
QPushButton[nav="true"]:hover {{
    background-color: rgba(255, 255, 255, 0.035);
    color: {TEXT};
}}
QPushButton[nav="true"]:checked {{
    background-color: rgba(45, 212, 191, 0.10);
    border: 1px solid rgba(45, 212, 191, 0.22);
    color: #CCFBF1;
    font-weight: 650;
}}
QLineEdit {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 9px 11px;
    selection-background-color: {ACCENT_DARK};
}}
QLineEdit:focus {{
    border-color: {ACCENT_DARK};
}}
QCheckBox {{
    spacing: 9px;
    color: {TEXT};
}}
QCheckBox::indicator {{
    width: 17px;
    height: 17px;
    border-radius: 4px;
    border: 1px solid {BORDER};
    background-color: {BG_ELEVATED};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT};
}}
QRadioButton {{
    spacing: 10px;
    color: {TEXT};
}}
QRadioButton::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 8px;
    border: 1px solid {BORDER};
    background-color: {BG_ELEVATED};
}}
QRadioButton::indicator:checked {{
    background-color: {ACCENT};
    border: 4px solid #0B1728;
}}
QFrame[option="true"] {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QFrame[option="true"][selected="true"] {{
    background-color: rgba(45, 212, 191, 0.05);
    border: 1px solid rgba(45, 212, 191, 0.50);
}}
QTableWidget {{
    background-color: {CARD};
    alternate-background-color: {CARD_SOFT};
    border: 1px solid {BORDER};
    border-radius: 10px;
    gridline-color: {BORDER};
    selection-background-color: rgba(45, 212, 191, 0.13);
    selection-color: {TEXT};
}}
QTableWidget::item {{
    padding: 7px;
    border: none;
}}
QHeaderView::section {{
    background-color: {BG_ELEVATED};
    color: {MUTED};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 8px;
    font-size: 11px;
    font-weight: 600;
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #263A55;
    min-height: 28px;
    border-radius: 4px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 9px;
}}
QScrollBar::handle:horizontal {{
    background: #263A55;
    min-width: 28px;
    border-radius: 4px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}
QMessageBox {{
    background-color: {BG_ELEVATED};
}}
QProgressBar {{
    background-color: {CARD_SOFT};
    border: none;
    border-radius: 4px;
    height: 7px;
    text-align: center;
}}
QProgressBar::chunk {{
    background-color: {ACCENT};
    border-radius: 4px;
}}
QSplitter::handle {{
    background: {BORDER};
}}
QMenu {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    padding: 5px;
}}
QMenu::item {{
    padding: 7px 20px;
    border-radius: 5px;
}}
QMenu::item:selected {{
    background-color: rgba(45, 212, 191, 0.12);
}}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    font = QFont("Helvetica Neue")
    font.setPointSize(10)
    app.setFont(font)
    app.setStyleSheet(QSS)


def tone_color(tone: str) -> QColor:
    return {
        "good": QColor(ACCENT),
        "warn": QColor(AMBER),
        "bad": QColor(DANGER),
        "demo": QColor(SYNTHETIC),
        "info": QColor(BLUE),
    }.get(tone, QColor(MUTED))
