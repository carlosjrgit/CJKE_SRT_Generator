"""
Card de progresso em tempo real seguindo o Design System Flat, Dark e Técnico.
"""

from PySide6.QtWidgets import QFrame, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar
from PySide6.QtCore import Qt
from ui.theme import COLOR_ACCENT, COLOR_TEXT_PRIMARY, COLOR_TEXT_SECONDARY


class ProgressCard(QFrame):
    """Componente que exibe o progresso de transcrição, estatísticas e status atual."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("statusCard")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        # Cabeçalho do Card: Status da etapa atual
        top_layout = QHBoxLayout()
        self.lbl_stage = QLabel("Pronto para iniciar")
        self.lbl_stage.setStyleSheet(f"font-weight: 600; color: {COLOR_ACCENT}; font-size: 13px;")
        top_layout.addWidget(self.lbl_stage)

        top_layout.addStretch()

        self.lbl_percent = QLabel("0.0%")
        self.lbl_percent.setStyleSheet(f"font-weight: 600; color: {COLOR_TEXT_PRIMARY}; font-size: 14px; font-family: 'JetBrains Mono', 'Consolas', monospace;")
        top_layout.addWidget(self.lbl_percent)

        layout.addLayout(top_layout)

        # Barra de Progresso Flat
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)  # Precisão de 0.1%
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        layout.addWidget(self.progress_bar)

        # Rodapé de Estatísticas: Tempo processado / total e Velocidade/ETA
        stats_layout = QHBoxLayout()

        self.lbl_time = QLabel("00:00:00 / 00:00:00")
        self.lbl_time.setObjectName("subText")
        self.lbl_time.setStyleSheet("font-family: 'JetBrains Mono', 'Consolas', monospace; font-size: 12px;")
        stats_layout.addWidget(self.lbl_time)

        stats_layout.addStretch()

        self.lbl_speed_eta = QLabel("")
        self.lbl_speed_eta.setObjectName("subText")
        self.lbl_speed_eta.setStyleSheet("font-family: 'JetBrains Mono', 'Consolas', monospace; font-size: 12px;")
        stats_layout.addWidget(self.lbl_speed_eta)

        layout.addLayout(stats_layout)

    def set_stage(self, stage_text: str) -> None:
        self.lbl_stage.setText(stage_text)

    def update_progress(
        self,
        processed_sec: float,
        total_sec: float,
        speed_factor: float = 0.0,
        eta_sec: float = 0.0,
    ) -> None:
        if total_sec <= 0:
            return

        percent = min(100.0, max(0.0, (processed_sec / total_sec) * 100.0))
        self.progress_bar.setValue(int(percent * 10))
        self.lbl_percent.setText(f"{percent:.1f}%")

        # Formatação de tempos
        curr_str = self._format_sec(processed_sec)
        total_str = self._format_sec(total_sec)
        self.lbl_time.setText(f"{curr_str} / {total_str}")

        # Velocidade e ETA
        if speed_factor > 0 and eta_sec > 0:
            eta_str = self._format_sec(eta_sec)
            self.lbl_speed_eta.setText(f"Velocidade: {speed_factor:.1f}x  •  Restante: ~{eta_str}")
        elif speed_factor > 0:
            self.lbl_speed_eta.setText(f"Velocidade: {speed_factor:.1f}x")
        else:
            self.lbl_speed_eta.setText("")

    def reset(self) -> None:
        self.progress_bar.setValue(0)
        self.lbl_percent.setText("0.0%")
        self.lbl_stage.setText("Pronto para iniciar")
        self.lbl_time.setText("00:00:00 / 00:00:00")
        self.lbl_speed_eta.setText("")

    @staticmethod
    def _format_sec(seconds: float) -> str:
        s = int(max(0.0, seconds))
        h = s // 3600
        m = (s % 3600) // 60
        sec = s % 60
        return f"{h:02d}:{m:02d}:{sec:02d}"
