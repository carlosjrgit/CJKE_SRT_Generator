"""
Ponto de entrada principal do Gerador de Legendas SRT.
"""

from pathlib import Path
import logging
import sys

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QIcon
from PySide6.QtCore import Qt

from core.config import CONFIG
from core.logging_setup import setup_logging
from core.hardware import setup_cuda_dll_paths
from ui.main_window import MainWindow

logger = logging.getLogger(__name__)


def main() -> int:
    # 1. Configurar caminhos de DLLs CUDA no Windows
    setup_cuda_dll_paths()

    # 2. Configurar logging centralizado
    setup_logging(log_level=logging.INFO)

    # 2. Configurações para telas High-DPI no Windows e outros SOs
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    # 3. Inicializar QApplication
    app = QApplication(sys.argv)
    app.setApplicationName(CONFIG.app_name)
    app.setApplicationVersion(CONFIG.app_version)
    app.setOrganizationName("CJRDOOM")

    logo_path = CONFIG.get_asset_path("ui/assets/logo.jpg")
    if logo_path.exists():
        app.setWindowIcon(QIcon(str(logo_path)))

    # 4. Criar e exibir janela principal
    try:
        window = MainWindow()
        window.show()
    except Exception as e:
        logger.exception("Falha fatal ao inicializar a interface gráfica.")
        return 1

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
