"""
Diálogo para visualização de logs técnicos em tempo real.
"""

from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QPlainTextEdit, QPushButton, QApplication
from PySide6.QtCore import Qt


class LogViewerDialog(QDialog):
    """Janela modal para visualização de logs técnicos e diagnóstico."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Logs Técnicos de Execução — Gerador de Legendas SRT")
        self.resize(750, 480)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        self.text_edit = QPlainTextEdit()
        self.text_edit.setReadOnly(True)
        layout.addWidget(self.text_edit)

        btn_layout = QHBoxLayout()
        self.btn_copy = QPushButton("Copiar Logs")
        self.btn_copy.clicked.connect(self._copy_to_clipboard)
        btn_layout.addWidget(self.btn_copy)

        self.btn_clear = QPushButton("Limpar Tela")
        self.btn_clear.clicked.connect(self.text_edit.clear)
        btn_layout.addWidget(self.btn_clear)

        btn_layout.addStretch()

        self.btn_close = QPushButton("Fechar")
        self.btn_close.clicked.connect(self.accept)
        btn_layout.addWidget(self.btn_close)

        layout.addLayout(btn_layout)

    def append_log(self, text: str) -> None:
        self.text_edit.appendPlainText(text)
        # Auto-scroll para a linha mais recente
        self.text_edit.verticalScrollBar().setValue(self.text_edit.verticalScrollBar().maximum())

    def _copy_to_clipboard(self) -> None:
        clipboard = QApplication.clipboard()
        clipboard.setText(self.text_edit.toPlainText())
