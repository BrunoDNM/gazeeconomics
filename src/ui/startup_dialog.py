"""Consent, pseudonymous identifier and real/demo mode selection."""

from __future__ import annotations

import secrets

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .theme import ACCENT, SYNTHETIC
from .widgets import Banner, BrandMark, Card, button, label, repolish


class StartupDialog(QDialog):
    def __init__(self, *, default_demo: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("GazeEconomics — início da sessão")
        self.setMinimumSize(760, 690)
        self.resize(780, 760)
        self.participant_id = ""
        self.is_synthetic = default_demo
        self._build_ui(default_demo)

    def _build_ui(self, default_demo: bool) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 20)
        root.setSpacing(16)

        header = QHBoxLayout()
        header.setSpacing(14)
        header.addWidget(BrandMark())
        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        title = label("GazeEconomics", "brand")
        subtitle = label("Eye tracking por webcam + decisões econômicas · MVP local", "muted")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)
        version = label("v0.1 · dados locais", "small")
        header.addWidget(version, alignment=Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(14)

        layout.addWidget(
            Banner(
                "Recompensas hipotéticas: nenhum pagamento real é feito. "
                "O rastreamento por webcam é aproximado e não é um dispositivo médico.",
                "warning",
            )
        )

        privacy = Card()
        privacy.body.addWidget(label("Privacidade e consentimento", "sectionTitle"))
        privacy_text = (
            "A webcam é processada apenas na memória deste computador. "
            "Nenhum vídeo, imagem ou frame é gravado ou enviado para servidores.\n\n"
            "São salvos localmente: identificador pseudônimo, dados de calibração "
            "(features dos olhos/cabeça, não imagens), tentativas, escolhas, tempos, "
            "coordenadas estimadas do olhar, região observada e indicadores de qualidade.\n\n"
            "Você pode excluir qualquer sessão a qualquer momento na aba Privacidade."
        )
        privacy.body.addWidget(label(privacy_text, "muted", word_wrap=True))
        layout.addWidget(privacy)

        participant_card = Card()
        participant_card.body.addWidget(label("Identificador do participante", "sectionTitle"))
        participant_card.body.addWidget(
            label(
                "Use um código pseudônimo. Não use seu nome completo, e-mail ou outro dado pessoal.",
                "muted",
                word_wrap=True,
            )
        )
        id_row = QHBoxLayout()
        id_row.setSpacing(8)
        self.id_input = QLineEdit()
        self.id_input.setPlaceholderText("Ex.: P-7F3A2C")
        self.id_input.setText("P-" + secrets.token_hex(3).upper())
        self.id_input.setMaxLength(64)
        id_row.addWidget(self.id_input, 1)
        regenerate = button("Gerar outro", "secondary")
        regenerate.clicked.connect(self._regenerate)
        id_row.addWidget(regenerate)
        participant_card.body.addLayout(id_row)
        layout.addWidget(participant_card)

        mode_card = Card()
        mode_card.body.addWidget(label("Modo de execução", "sectionTitle"))
        mode_card.body.addWidget(
            label(
                "No modo demonstração, todo o olhar é sintético e a webcam não é usada.",
                "muted",
                word_wrap=True,
            )
        )

        self.real_option = self._mode_option(
            "Webcam (dados reais)",
            "Calibração de 9 pontos + 4 pontos de validação. Requer permissão de câmera.",
            "REAL",
        )
        self.demo_option = self._mode_option(
            "Modo demonstração (dados sintéticos)",
            "Olhar simulado pela posição do mouse. Interface e métricas completas, "
            "sem validade científica.",
            "DEMO",
        )
        self.real_radio = self.real_option.findChild(QRadioButton)
        self.demo_radio = self.demo_option.findChild(QRadioButton)
        assert self.real_radio is not None and self.demo_radio is not None
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.real_radio)
        self.mode_group.addButton(self.demo_radio)
        if default_demo:
            self.demo_radio.setChecked(True)
        else:
            self.real_radio.setChecked(True)
        self.real_radio.toggled.connect(self._update_mode_styles)
        self.demo_radio.toggled.connect(self._update_mode_styles)
        for option in (self.real_option, self.demo_option):
            option.mousePressEvent = lambda event, opt=option: self._select_option(opt)  # type: ignore[method-assign]
            mode_card.body.addWidget(option)
        layout.addWidget(mode_card)

        self.consent = QCheckBox(
            "Li o aviso de privacidade e concordo em participar desta sessão local."
        )
        self.consent.stateChanged.connect(self._validate)
        layout.addWidget(self.consent)

        self.error_label = label("", "danger", word_wrap=True)
        self.error_label.hide()
        layout.addWidget(self.error_label)
        layout.addStretch(1)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        footer = QHBoxLayout()
        footer.setSpacing(10)
        cancel = button("Sair", "ghost")
        cancel.clicked.connect(self.reject)
        self.continue_button = button("Criar sessão local", "primary")
        self.continue_button.clicked.connect(self._accept)
        footer.addWidget(cancel)
        footer.addStretch(1)
        footer.addWidget(self.continue_button)
        root.addLayout(footer)

        self.id_input.textChanged.connect(self._validate)
        self._update_mode_styles()
        self._validate()

    def _mode_option(self, title: str, description: str, badge: str) -> QFrame:
        frame = QFrame()
        frame.setProperty("option", True)
        frame.setProperty("selected", False)
        frame.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        radio = QRadioButton(title)
        radio.setStyleSheet("font-weight: 600;")
        text_box = QVBoxLayout()
        text_box.setSpacing(2)
        text_box.addWidget(radio)
        text_box.addWidget(label(description, "small", word_wrap=True))
        layout.addLayout(text_box, 1)
        badge_label = label(badge, "small")
        badge_label.setStyleSheet(
            f"color: {SYNTHETIC if badge == 'DEMO' else ACCENT}; font-weight: 700;"
        )
        layout.addWidget(badge_label, alignment=Qt.AlignmentFlag.AlignTop)
        return frame

    def _select_option(self, option: QFrame) -> None:
        radio = option.findChild(QRadioButton)
        if radio is not None:
            radio.setChecked(True)

    def _update_mode_styles(self) -> None:
        for frame, radio in (
            (self.real_option, self.real_radio),
            (self.demo_option, self.demo_radio),
        ):
            frame.setProperty("selected", radio.isChecked())
            repolish(frame)
        self.is_synthetic = self.demo_radio.isChecked()

    def _regenerate(self) -> None:
        self.id_input.setText("P-" + secrets.token_hex(3).upper())

    def _validate(self) -> None:
        participant = self.id_input.text().strip()
        ok = bool(participant) and self.consent.isChecked()
        self.continue_button.setEnabled(ok)
        if participant and len(participant) > 64:
            self.error_label.setText("O identificador deve ter no máximo 64 caracteres.")
            self.error_label.show()
        else:
            self.error_label.hide()

    def _accept(self) -> None:
        participant = " ".join(self.id_input.text().split())
        if not participant:
            self.error_label.setText("Informe um identificador pseudônimo.")
            self.error_label.show()
            return
        if not self.consent.isChecked():
            return
        self.participant_id = participant
        self.is_synthetic = self.demo_radio.isChecked()
        self.accept()
