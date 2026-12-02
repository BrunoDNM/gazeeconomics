"""Main content pages for the desktop application."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..analysis import SessionSummary
from ..calibration import calibration_summary
from ..experiment import format_brl
from ..models import quality_label
from ..storage import SessionInfo, StoredCalibration
from .theme import ACCENT, AMBER, DANGER
from .widgets import (
    Banner,
    CalibrationDiagram,
    Card,
    MetricTile,
    Pill,
    button,
    format_seconds,
    label,
    percent,
)


def _friendly_datetime(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.astimezone().strftime("%d/%m/%Y %H:%M")
    except (ValueError, TypeError):
        return value or "—"


def _short_id(value: str) -> str:
    return value.split("_")[-1][:8].upper()


class CalibrationPage(QWidget):
    calibrate_requested = Signal()
    validate_requested = Signal()

    def __init__(self, is_synthetic: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.is_synthetic = is_synthetic
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 20, 26, 26)
        layout.setSpacing(14)
        self.mode_banner = Banner("", "synthetic")
        if is_synthetic:
            self.mode_banner.setText(
                "MODO DEMONSTRAÇÃO: a calibração abaixo é gerada com features sintéticas. "
                "Ela testa a interface e o modelo Ridge, não a acurácia de uma webcam."
            )
            layout.addWidget(self.mode_banner)
        self.error_banner = Banner("", "warning")
        self.error_banner.hide()
        layout.addWidget(self.error_banner)

        status_card = Card()
        status_row = QHBoxLayout()
        status_row.setSpacing(16)
        info = QVBoxLayout()
        info.setSpacing(5)
        self.status_pill = Pill("Sem calibração", "warn")
        self.status_pill.setMaximumWidth(300)
        info.addWidget(self.status_pill)
        self.status_title = label("Calibre o olhar antes de continuar", "sectionTitle")
        info.addWidget(self.status_title)
        self.status_detail = label(
            "A calibração de nove pontos treina um modelo Ridge que traduz "
            "features dos olhos e da cabeça em coordenadas de tela.",
            "muted",
            word_wrap=True,
        )
        info.addWidget(self.status_detail)
        status_row.addLayout(info, 1)
        self.calibrate_button = button("Iniciar calibração", "primary")
        self.calibrate_button.clicked.connect(self.calibrate_requested)
        status_row.addWidget(self.calibrate_button, alignment=Qt.AlignmentFlag.AlignVCenter)
        self.validate_button = button("Validar modelo fixo", "secondary")
        self.validate_button.clicked.connect(self.validate_requested)
        status_row.addWidget(self.validate_button, alignment=Qt.AlignmentFlag.AlignVCenter)
        status_card.body.addLayout(status_row)
        layout.addWidget(status_card)

        row = QHBoxLayout()
        row.setSpacing(14)
        explanation = Card()
        explanation.body.addWidget(label("Como funciona", "sectionTitle"))
        diagram_row = QHBoxLayout()
        diagram = CalibrationDiagram()
        diagram.setFixedWidth(190)
        diagram_row.addWidget(diagram)
        explanation_text = label(
            "1. Nove pontos de treino cobrem a tela.\n"
            "2. Quatro pontos adicionais validam o modelo sem participar do treino.\n"
            "3. O erro é exibido em pixels e em porcentagem da diagonal.\n"
            "4. O rastreamento suaviza o movimento e pausa quando o rosto desaparece.",
            "muted",
            word_wrap=True,
        )
        diagram_row.addWidget(explanation_text, 1)
        explanation.body.addLayout(diagram_row)
        explanation.body.addWidget(
            label(
                "As features usam posições relativas da íris, abertura ocular e "
                "pose da cabeça. A posição da íris em pixels não é tratada como "
                "coordenada absoluta da tela.",
                "small",
                word_wrap=True,
            )
        )
        row.addWidget(explanation, 3)

        metrics_card = Card()
        metrics_card.body.addWidget(label("Validação do modelo", "cardTitle"))
        self.metric_median = label("—", "metricSmall")
        self.metric_p90 = label("—", "metricSmall")
        self.metric_samples = label("—", "small")
        metrics_card.body.addWidget(label("Erro mediano", "small"))
        metrics_card.body.addWidget(self.metric_median)
        metrics_card.body.addWidget(label("Erro P90", "small"))
        metrics_card.body.addWidget(self.metric_p90)
        metrics_card.body.addWidget(self.metric_samples)
        row.addWidget(metrics_card, 2)
        layout.addLayout(row, 1)

        note = Card(soft=True)
        note.body.addWidget(
            label(
                "Importante: a acurácia depende de iluminação, distância, pose e "
                "características individuais. O erro de validação é uma estimativa, "
                "não uma garantia. Este MVP não substitui equipamentos dedicados.",
                "small",
                word_wrap=True,
            )
        )
        layout.addWidget(note)
        layout.addStretch(1)

    def set_state(
        self,
        calibration: StoredCalibration | None,
        *,
        waiting_message: str = "",
    ) -> None:
        self.error_banner.hide()
        if waiting_message:
            self.error_banner.setText(waiting_message)
            self.error_banner.show()
        if calibration is None:
            self.status_pill.update_status("Sem calibração", "warn")
            self.status_title.setText("Calibre o olhar antes de continuar")
            self.status_detail.setText(
                "A calibração de nove pontos treina um modelo Ridge que traduz "
                "features dos olhos e da cabeça em coordenadas de tela."
            )
            self.metric_median.setText("—")
            self.metric_p90.setText("—")
            self.metric_samples.setText("Nenhuma validação disponível.")
            self.calibrate_button.setText(
                "Gerar calibração sintética" if self.is_synthetic else "Iniciar calibração"
            )
            return
        metrics = calibration.metrics
        self.status_pill.update_status(
            f"Calibrado · qualidade {metrics.label if metrics else '—'}",
            "good" if metrics and metrics.label == "boa" else "warn",
        )
        self.status_title.setText("Modelo de olhar ativo")
        self.status_detail.setText(
            f"Calibração criada em {_friendly_datetime(calibration.created_at)} · "
            f"{calibration.train_count} amostras de treino · "
            f"{calibration.validation_count or metrics.n if metrics else 0} amostras de validação."
        )
        if metrics:
            self.metric_median.setText(
                f"{metrics.median_px:.0f} px  ({metrics.diag_fraction * 100:.1f}% diagonal)"
            )
            self.metric_p90.setText(f"{metrics.p90_px:.0f} px")
            kind = (
                "validação independente"
                if metrics.kind == "independent"
                else "validação cruzada (menos robusta)"
            )
            self.metric_samples.setText(f"{kind} · n = {metrics.n}")
        self.calibrate_button.setText(
            "Gerar nova calibração sintética" if self.is_synthetic else "Recalibrar com webcam"
        )


class GazePage(QWidget):
    test_requested = Signal()

    def __init__(self, is_synthetic: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.is_synthetic = is_synthetic
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 20, 26, 26)
        layout.setSpacing(14)
        if is_synthetic:
            layout.addWidget(
                Banner(
                    "MODO DEMONSTRAÇÃO: o marcador segue a posição do mouse, "
                    "não os seus olhos. Nenhuma webcam é acessada.",
                    "synthetic",
                )
            )
        card = Card()
        card.body.addWidget(label("Visualize a estimativa do olhar", "sectionTitle"))
        card.body.addWidget(
            label(
                "Abra o teste em tela cheia para ver um marcador na posição "
                "estimada do olhar. O cursor real do sistema não é movido.\n\n"
                "O marcador desaparece quando o rosto não é visível. A cor e o "
                "valor de qualidade indicam a confiança heurística da estimativa; "
                "vermelho ou amarelo significa que a posição deve ser interpretada "
                "com cautela.",
                "muted",
                word_wrap=True,
            )
        )
        status_row = QHBoxLayout()
        self.calibration_pill = Pill("Sem calibração", "warn")
        status_row.addWidget(self.calibration_pill)
        status_row.addStretch(1)
        self.test_button = button("Iniciar teste de olhar em tela cheia", "primary")
        self.test_button.clicked.connect(self.test_requested)
        status_row.addWidget(self.test_button)
        card.body.addLayout(status_row)
        self.requirement_label = label(
            "A calibração é necessária para estimar coordenadas de tela.", "small"
        )
        card.body.addWidget(self.requirement_label)
        layout.addWidget(card)

        row = QHBoxLayout()
        row.setSpacing(14)
        limits = Card()
        limits.body.addWidget(label("O que observar", "cardTitle"))
        limits.body.addWidget(
            label(
                "• O marcador deve acompanhar pontos conhecidos da tela.\n"
                "• Afaste-se e mova a cabeça lentamente para ver a degradação.\n"
                "• Cubra o rosto: as estimativas devem parar imediatamente.\n"
                "• Compare o erro percebido com a validação da calibração.",
                "muted",
                word_wrap=True,
            )
        )
        row.addWidget(limits, 1)
        privacy = Card()
        privacy.body.addWidget(label("Privacidade", "cardTitle"))
        privacy.body.addWidget(
            label(
                "Os frames da webcam existem apenas em memória e são descartados "
                "após o processamento. O teste não grava vídeo e não move o cursor.",
                "muted",
                word_wrap=True,
            )
        )
        row.addWidget(privacy, 1)
        layout.addLayout(row)
        layout.addStretch(1)
        self._calibrated = False

    def set_state(self, calibration: StoredCalibration | None) -> None:
        self._calibrated = calibration is not None
        self.test_button.setEnabled(calibration is not None)
        if calibration is None:
            self.calibration_pill.update_status("Calibração necessária", "warn")
            self.requirement_label.setText(
                "Conclua a calibração na aba Calibração antes de iniciar o teste."
            )
            return
        metrics = calibration.metrics
        self.calibration_pill.update_status(
            f"Calibração pronta · erro mediano {metrics.median_px:.0f} px"
            if metrics
            else "Calibração pronta",
            "good" if metrics and metrics.label == "boa" else "warn",
        )
        self.requirement_label.setText(
            "O teste usa a calibração ativa. Pressione Esc para encerrar e liberar a câmera."
            if not self.is_synthetic
            else "Modo demonstração: nenhuma câmera será aberta."
        )


class ExperimentPage(QWidget):
    start_requested = Signal()
    results_requested = Signal()

    def __init__(
        self,
        is_synthetic: bool,
        trial_count: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.is_synthetic = is_synthetic
        self.trial_count = trial_count
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 20, 26, 26)
        layout.setSpacing(14)
        if is_synthetic:
            layout.addWidget(
                Banner(
                    "MODO DEMONSTRAÇÃO: escolhas e métricas são reais dentro do app, "
                    "mas o olhar é sintético (posição do mouse). Não use como evidência "
                    "de validade científica.",
                    "synthetic",
                )
            )
        layout.addWidget(
            Banner(
                "As recompensas são hipotéticas. Nenhum valor será pago ou recebido.",
                "warning",
            )
        )

        main_card = Card()
        main_card.body.addWidget(label("Duas alternativas, uma escolha", "sectionTitle"))
        main_card.body.addWidget(
            label(
                "Em cada tentativa, compare uma alternativa com valor garantido e "
                "outra com probabilidade de ganho. A posição esquerda/direita é "
                "randomizada. Escolha com ← → ou clicando; não há resposta certa.\n\n"
                "O olhar é registrado em segundo plano entre a apresentação das "
                "alternativas e a escolha. Nenhum marcador é exibido durante as "
                "tentativas para não interferir na decisão.",
                "muted",
                word_wrap=True,
            )
        )
        stats = QHBoxLayout()
        for title, value, subtitle in (
            ("Tentativas", str(trial_count), "por sessão"),
            ("Recompensas", "Hipótéticas", "sem pagamento real"),
            ("Posições", "Randomizadas", "esquerda / direita"),
            ("Atenção", "Aproximada", "medida por webcam"),
        ):
            tile = MetricTile(title, value, subtitle)
            stats.addWidget(tile)
        main_card.body.addLayout(stats)
        actions = QHBoxLayout()
        self.calibration_pill = Pill("Sem calibração", "warn")
        actions.addWidget(self.calibration_pill)
        actions.addStretch(1)
        self.results_button = button("Ver resultados", "secondary")
        self.results_button.clicked.connect(self.results_requested)
        actions.addWidget(self.results_button)
        self.start_button = button("Iniciar experimento", "primary")
        self.start_button.clicked.connect(self.start_requested)
        actions.addWidget(self.start_button)
        main_card.body.addLayout(actions)
        layout.addWidget(main_card)

        row = QHBoxLayout()
        row.setSpacing(14)
        protocol = Card()
        protocol.body.addWidget(label("Protocolo e métricas", "cardTitle"))
        protocol.body.addWidget(
            label(
                "• Escolha da alternativa arriscada e tempo de decisão.\n"
                "• Tempo estimado de atenção em cada alternativa.\n"
                "• Fixações aproximadas por I-DT (limiar de dispersão).\n"
                "• Qualidade e cobertura do rastreamento por tentativa.\n\n"
                "Amostras de baixa qualidade não são usadas para imputar atenção.",
                "muted",
                word_wrap=True,
            )
        )
        row.addWidget(protocol, 1)
        privacy = Card()
        privacy.body.addWidget(label("Privacidade", "cardTitle"))
        privacy.body.addWidget(
            label(
                "Somente o identificador pseudônimo, as escolhas, tempos, "
                "coordenadas estimadas e indicadores de qualidade são salvos. "
                "Nenhuma imagem da webcam é armazenada. Você pode excluir a "
                "sessão na aba Privacidade.",
                "muted",
                word_wrap=True,
            )
        )
        row.addWidget(privacy, 1)
        layout.addLayout(row)
        layout.addStretch(1)
        self._calibrated = False

    def set_state(
        self,
        calibration: StoredCalibration | None,
        *,
        completed_trials: int = 0,
    ) -> None:
        self._calibrated = calibration is not None
        self.start_button.setEnabled(calibration is not None)
        self.results_button.setEnabled(completed_trials > 0)
        metrics = calibration.metrics if calibration else None
        if calibration is None:
            self.calibration_pill.update_status("Calibração necessária", "warn")
        else:
            self.calibration_pill.update_status(
                f"Erro mediano {metrics.median_px:.0f} px" if metrics else "Calibração pronta",
                "good" if metrics and metrics.label == "boa" else "warn",
            )


class ResultsPage(QWidget):
    refresh_requested = Signal()
    export_requested = Signal()
    delete_requested = Signal()

    def __init__(self, is_synthetic: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.is_synthetic = is_synthetic
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 20, 26, 26)
        layout.setSpacing(14)
        self.synthetic_banner = Banner(
            "DADOS SINTÉTICOS: estes resultados demonstram o pipeline, "
            "não medições reais de olhar.",
            "synthetic",
        )
        if is_synthetic:
            layout.addWidget(self.synthetic_banner)
        self.caveat = Banner(
            "As métricas de atenção são aproximadas. Verifique o erro de calibração "
            "e a cobertura de qualidade antes de interpretar qualquer resultado.",
            "warning",
        )
        layout.addWidget(self.caveat)

        header = QHBoxLayout()
        header.addWidget(label("Resumo da sessão atual", "sectionTitle"))
        header.addStretch(1)
        refresh = button("Atualizar", "secondary")
        refresh.clicked.connect(self.refresh_requested)
        header.addWidget(refresh)
        self.export_button = button("Exportar CSV", "secondary")
        self.export_button.clicked.connect(self.export_requested)
        header.addWidget(self.export_button)
        self.delete_button = button("Excluir sessão", "danger")
        self.delete_button.clicked.connect(self.delete_requested)
        header.addWidget(self.delete_button)
        layout.addLayout(header)

        self.metrics_grid = QGridLayout()
        self.metrics_grid.setHorizontalSpacing(10)
        self.metrics_grid.setVerticalSpacing(10)
        self.metric_completed = MetricTile("Tentativas", "—")
        self.metric_risky = MetricTile("Alternativa arriscada", "—")
        self.metric_time = MetricTile("Tempo de decisão", "—")
        self.metric_quality = MetricTile("Qualidade média", "—")
        self.metric_left = MetricTile("Atenção à esquerda", "—")
        self.metric_right = MetricTile("Atenção à direita", "—")
        for index, metric in enumerate(
            (
                self.metric_completed,
                self.metric_risky,
                self.metric_time,
                self.metric_quality,
                self.metric_left,
                self.metric_right,
            )
        ):
            self.metrics_grid.addWidget(metric, index // 3, index % 3)
        layout.addLayout(self.metrics_grid)

        self.calibration_card = Card(soft=True)
        self.calibration_label = label("Calibração: —", "muted", word_wrap=True)
        self.calibration_card.body.addWidget(self.calibration_label)
        layout.addWidget(self.calibration_card)

        table_header = QHBoxLayout()
        table_header.addWidget(label("Tentativas", "sectionTitle"))
        table_header.addStretch(1)
        self.quality_warning = label("", "warning")
        table_header.addWidget(self.quality_warning)
        layout.addLayout(table_header)
        self.empty_label = label(
            "Nenhuma tentativa concluída nesta sessão. Faça o experimento ou "
            "use o modo demonstração.",
            "muted",
            word_wrap=True,
        )
        layout.addWidget(self.empty_label)
        self.table = QTableWidget(0, 10)
        self.table.setHorizontalHeaderLabels(
            [
                "#",
                "Esquerda",
                "Direita",
                "Escolha",
                "Tempo",
                "Atenção E",
                "Atenção D",
                "Fixações",
                "Qualidade",
                "Observações",
            ]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(280)
        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header_view.setStretchLastSection(True)
        layout.addWidget(self.table)
        self.summary_notes = label("", "small", word_wrap=True)
        layout.addWidget(self.summary_notes)
        layout.addStretch(1)
        self._has_data = False

    def set_data(
        self,
        records: Sequence,
        summary: SessionSummary,
        calibration: StoredCalibration | None,
        session: SessionInfo,
    ) -> None:
        self._has_data = bool(records)
        self.synthetic_banner.setVisible(session.is_synthetic)
        completed = summary.completed_trials
        self.metric_completed.set_value(
            f"{completed}/{summary.total_trials}",
            f"{summary.timed_out_trials} sem resposta",
        )
        risky = "—" if summary.risky_frequency is None else percent(summary.risky_frequency)
        self.metric_risky.set_value(risky, f"{summary.risky_choices} escolha(s) arriscada(s)")
        mean_time = (
            "—"
            if summary.mean_decision_time_s is None
            else format_seconds(summary.mean_decision_time_s)
        )
        median_time = (
            "—"
            if summary.median_decision_time_s is None
            else format_seconds(summary.median_decision_time_s)
        )
        self.metric_time.set_value(mean_time, f"mediana {median_time}")
        self.metric_quality.set_value(
            percent(summary.mean_quality),
            f"{quality_label(summary.mean_quality)} · cobertura {percent(summary.usable_quality_ratio)}",
        )
        self.metric_left.set_value(
            format_seconds(summary.left_dwell_s),
            f"{summary.left_fixations} fixações aprox.",
        )
        self.metric_right.set_value(
            format_seconds(summary.right_dwell_s),
            f"{summary.right_fixations} fixações aprox.",
        )
        if calibration and calibration.metrics:
            metrics = calibration.metrics
            kind = (
                "validação independente"
                if metrics.kind == "independent"
                else "validação cruzada por ponto"
            )
            self.calibration_label.setText(
                f"Calibração: {calibration_summary(metrics)} "
                f"Método: {kind}. Criada em {_friendly_datetime(calibration.created_at)}."
            )
        elif calibration:
            self.calibration_label.setText(
                f"Calibração ativa criada em {_friendly_datetime(calibration.created_at)}."
            )
        else:
            self.calibration_label.setText("Calibração: nenhuma calibração ativa.")
        self.empty_label.setVisible(not records)
        self.table.setVisible(bool(records))
        self.export_button.setEnabled(bool(records))
        self.delete_button.setEnabled(True)
        self.table.setRowCount(len(records))
        limited = 0
        for row, record in enumerate(records):
            metrics = record.metrics
            if metrics.quality_label in ("limitada", "insuficiente"):
                limited += 1
            left = f"{record.trial.left.title} · {format_brl(record.trial.left.amount)}"
            right = f"{record.trial.right.title} · {format_brl(record.trial.right.amount)}"
            if record.chosen_side:
                chosen_kind = "arriscada" if record.chosen_kind == "risky" else "segura"
                choice = (
                    f"{'Esquerda' if record.chosen_side == 'left' else 'Direita'} ({chosen_kind})"
                )
            else:
                choice = "Sem resposta"
            values = [
                str(record.trial.index),
                left,
                right,
                choice,
                format_seconds(record.decision_time_s),
                format_seconds(metrics.left_dwell_s),
                format_seconds(metrics.right_dwell_s),
                str(metrics.total_fixations),
                f"{metrics.quality_label} ({percent(metrics.usable_quality_ratio)})",
                "Rastreamento limitado"
                if metrics.quality_label in ("limitada", "insuficiente")
                else "—",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip("\n".join(metrics.notes))
                if column in (0, 7):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if column == 8:
                    color = (
                        ACCENT
                        if metrics.quality_label == "boa"
                        else AMBER
                        if metrics.quality_label == "moderada"
                        else DANGER
                    )
                    item.setForeground(QColor(color))
                if column == 9 and metrics.quality_label in ("limitada", "insuficiente"):
                    item.setForeground(QColor(AMBER))
                self.table.setItem(row, column, item)
        self.table.resizeRowsToContents()
        self.quality_warning.setText(
            f"{limited} tentativa(s) com rastreamento limitado" if limited else ""
        )
        notes = " ".join(summary.notes)
        if session.is_synthetic:
            notes = "Dados sintéticos — não representam medições reais. " + notes
        self.summary_notes.setText(notes)
        if not records:
            self.metric_completed.set_value("0/0", "sem tentativas")
            self.metric_risky.set_value("—", "sem escolhas")
            self.metric_time.set_value("—", "sem tentativas")
            self.metric_quality.set_value("—", "sem dados")
            self.metric_left.set_value("—", "sem dados")
            self.metric_right.set_value("—", "sem dados")
            self.quality_warning.setText("")


class PrivacyPage(QWidget):
    delete_session_requested = Signal(str)
    delete_all_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._sessions: list[SessionInfo] = []
        self._current_session_id = ""
        self._db_path = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 20, 26, 26)
        layout.setSpacing(14)
        layout.addWidget(
            Banner(
                "Nenhuma imagem ou vídeo facial é gravado por padrão. "
                "A webcam é processada localmente, em memória.",
                "info",
            )
        )
        top_row = QHBoxLayout()
        top_row.setSpacing(14)
        privacy = Card()
        privacy.body.addWidget(label("O que é armazenado", "sectionTitle"))
        privacy.body.addWidget(
            label(
                "• Identificador pseudônimo e horários da sessão.\n"
                "• Features de calibração (números derivados dos olhos/cabeça).\n"
                "• Escolhas, valores, probabilidades e tempos de decisão.\n"
                "• Coordenadas estimadas do olhar, região e qualidade.\n\n"
                "Não são armazenados frames, imagens, áudio, nome ou e-mail. "
                "Os dados nunca são enviados para servidores.",
                "muted",
                word_wrap=True,
            )
        )
        top_row.addWidget(privacy, 3)
        storage_card = Card()
        storage_card.body.addWidget(label("Armazenamento local", "sectionTitle"))
        self.stats_label = label("—", "muted", word_wrap=True)
        storage_card.body.addWidget(self.stats_label)
        self.path_label = label("", "mono", word_wrap=True)
        storage_card.body.addWidget(self.path_label)
        open_folder = button("Abrir pasta de dados", "secondary")
        open_folder.clicked.connect(self._open_folder)
        storage_card.body.addWidget(open_folder)
        top_row.addWidget(storage_card, 2)
        layout.addLayout(top_row)

        header = QHBoxLayout()
        header.addWidget(label("Sessões armazenadas", "sectionTitle"))
        header.addStretch(1)
        self.delete_selected_button = button("Excluir sessão selecionada", "danger")
        self.delete_selected_button.setEnabled(False)
        self.delete_selected_button.clicked.connect(self._delete_selected)
        header.addWidget(self.delete_selected_button)
        delete_all = button("Excluir todas as sessões", "danger")
        delete_all.clicked.connect(self.delete_all_requested)
        header.addWidget(delete_all)
        layout.addLayout(header)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Sessão", "Participante", "Início", "Modo", "Tentativas", "Calibração"]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.setMinimumHeight(260)
        layout.addWidget(self.table)
        layout.addWidget(
            label(
                "Excluir uma sessão remove calibração, tentativas e amostras de olhar "
                "associadas. Esta ação não pode ser desfeita.",
                "small",
                word_wrap=True,
            )
        )
        layout.addStretch(1)

    def set_data(
        self,
        sessions: Sequence[SessionInfo],
        current_session_id: str,
        stats: dict,
        db_path: str,
    ) -> None:
        self._sessions = list(sessions)
        self._current_session_id = current_session_id
        self._db_path = db_path
        session_count = stats.get("sessions", 0)
        trial_count = stats.get("trials", 0)
        gaze_count = stats.get("gaze_points", 0)
        calibration_count = stats.get("calibrations", 0)
        self.stats_label.setText(
            f"{session_count} {'sessão' if session_count == 1 else 'sessões'} · "
            f"{trial_count} {'tentativa' if trial_count == 1 else 'tentativas'} · "
            f"{gaze_count} {'amostra' if gaze_count == 1 else 'amostras'} de olhar · "
            f"{calibration_count} {'calibração' if calibration_count == 1 else 'calibrações'}."
        )
        self.path_label.setText(f"Banco: {db_path}")
        self.table.setRowCount(len(sessions))
        selected_row = 0
        for row, session in enumerate(sessions):
            current = session.session_id == current_session_id
            values = [
                _short_id(session.session_id) + (" (atual)" if current else ""),
                session.participant_id,
                _friendly_datetime(session.started_at),
                "Sintético" if session.is_synthetic else "Webcam",
                str(session.trial_count),
                "Sim" if session.has_calibration else "Não",
            ]
            if current:
                selected_row = row
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if current:
                    item.setForeground(QColor(ACCENT))
                self.table.setItem(row, column, item)
        if sessions:
            self.table.selectRow(selected_row)
        self._selection_changed()

    def _selection_changed(self) -> None:
        self.delete_selected_button.setEnabled(bool(self.table.selectionModel().selectedRows()))

    def _selected_session(self) -> SessionInfo | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        index = rows[0].row()
        if 0 <= index < len(self._sessions):
            return self._sessions[index]
        return None

    def _delete_selected(self) -> None:
        session = self._selected_session()
        if session:
            self.delete_session_requested.emit(session.session_id)

    def _open_folder(self) -> None:
        if not self._db_path:
            return
        from pathlib import Path

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._db_path).parent)))
