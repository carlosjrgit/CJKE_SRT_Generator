"""
Testes para validar nome do aplicativo, aba Sobre, carregamento da logo e tokens do Design System.
"""

from pathlib import Path
import pytest
from PySide6.QtWidgets import QApplication

from core.config import CONFIG
from ui.theme import (
    COLOR_BACKGROUND, COLOR_SURFACE, COLOR_ACCENT,
    COLOR_BORDER_STRONG, COLOR_TEXT_PRIMARY
)
from ui.main_window import MainWindow


def test_app_configuration():
    """Garante que o nome oficial da aplicação foi atualizado para CJKE_SRT_Generator."""
    assert CONFIG.app_name == "CJKE_SRT_Generator"
    assert CONFIG.app_version == "1.0.0"


def test_design_tokens():
    """Garante que as cores oficiais do Design System Flat/Dark estão definidas corretamente."""
    assert COLOR_BACKGROUND == "#2E2D2D"
    assert COLOR_SURFACE == "#363535"
    assert COLOR_ACCENT == "#FFAC2B"
    assert COLOR_BORDER_STRONG == "#9E9E9E"
    assert COLOR_TEXT_PRIMARY == "#F0F0F0"


def test_main_window_tabs_and_about():
    """Garante que a MainWindow possui as abas Transcrição e Sobre com a logo correta."""
    app = QApplication.instance() or QApplication([])

    window = MainWindow()
    assert window.windowTitle().startswith("CJKE_SRT_Generator")

    # Verificar existência das abas
    assert hasattr(window, "tab_widget")
    assert window.tab_widget.count() == 2
    assert window.tab_widget.tabText(0) == "Transcrição"
    assert window.tab_widget.tabText(1) == "Sobre"

    # Verificar se o arquivo da logo existe
    logo_file = Path("ui/assets/logo.jpg")
    assert logo_file.is_file(), "Arquivo ui/assets/logo.jpg deve existir"
    assert logo_file.stat().st_size > 1000

    window.close()
