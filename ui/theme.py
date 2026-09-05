"""
Design System Oficial do CJKE_SRT_Generator.
Estética: Dark, Minimal, Flat, Geometric e Technical.
Princípio visual: Flat, not plain. Sem gradientes, sem glassmorphism, raio de 4px, bordas de 1px.
"""

# DESIGN TOKENS OFICIAIS
COLOR_BACKGROUND = "#2E2D2D"
COLOR_SURFACE = "#363535"
COLOR_SURFACE_ELEVATED = "#3D3C3C"
COLOR_SURFACE_ACTIVE = "#454444"
COLOR_SURFACE_DISABLED = "#303030"

COLOR_ACCENT = "#FFAC2B"
COLOR_ACCENT_HOVER = "#FFB74D"
COLOR_ACCENT_PRESSED = "#E09520"

COLOR_BORDER_STRONG = "#9E9E9E"
COLOR_BORDER_SUBTLE = "#4A4949"

COLOR_TEXT_PRIMARY = "#F0F0F0"
COLOR_TEXT_SECONDARY = "#BDBDBD"
COLOR_TEXT_DISABLED = "#666666"

COLOR_SUCCESS = "#4CAF50"
COLOR_WARNING = "#FFC107"
COLOR_ERROR = "#F44336"
COLOR_INFO = "#2196F3"

DARK_THEME_QSS = f"""
/* ==========================================================================
   RESET & BASE
   ========================================================================== */
QWidget {{
    background-color: {COLOR_BACKGROUND};
    color: {COLOR_TEXT_PRIMARY};
    font-family: "Inter", "Segoe UI", -apple-system, sans-serif;
    font-size: 14px;
    font-weight: 400;
}}

QMainWindow {{
    background-color: {COLOR_BACKGROUND};
}}

/* ==========================================================================
   TAB NAVIGATION (ABAS DA APLICAÇÃO)
   ========================================================================== */
QTabWidget::pane {{
    border: 1px solid {COLOR_BORDER_SUBTLE};
    background-color: {COLOR_BACKGROUND};
    border-radius: 4px;
    top: -1px;
}}

QTabBar::tab {{
    background-color: {COLOR_SURFACE};
    color: {COLOR_TEXT_SECONDARY};
    border: 1px solid {COLOR_BORDER_SUBTLE};
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    padding: 8px 20px;
    font-weight: 500;
    font-size: 14px;
    margin-right: 4px;
    min-width: 100px;
}}

QTabBar::tab:hover {{
    background-color: {COLOR_SURFACE_ELEVATED};
    color: {COLOR_TEXT_PRIMARY};
}}

QTabBar::tab:selected {{
    background-color: {COLOR_SURFACE_ACTIVE};
    color: {COLOR_TEXT_PRIMARY};
    border-top: 2px solid {COLOR_ACCENT};
    border-bottom: 1px solid {COLOR_SURFACE_ACTIVE};
}}

/* ==========================================================================
   SUPERFÍCIES E CARDS
   ========================================================================== */
QFrame#card {{
    background-color: {COLOR_SURFACE};
    border: 1px solid {COLOR_BORDER_SUBTLE};
    border-radius: 4px;
    padding: 16px;
}}

QFrame#cardElevated {{
    background-color: {COLOR_SURFACE_ELEVATED};
    border: 1px solid {COLOR_BORDER_SUBTLE};
    border-radius: 4px;
    padding: 16px;
}}

QFrame#statusCard {{
    background-color: {COLOR_SURFACE};
    border: 1px solid {COLOR_BORDER_SUBTLE};
    border-radius: 4px;
    padding: 14px;
}}

QFrame#logoFrame {{
    background-color: #FFFFFF;
    border: 1px solid {COLOR_BORDER_STRONG};
    border-radius: 4px;
    padding: 12px;
}}

/* ==========================================================================
   TIPOGRAFIA & RÓTULOS
   ========================================================================== */
QLabel {{
    color: {COLOR_TEXT_PRIMARY};
}}

QLabel#titleLabel {{
    font-size: 24px;
    font-weight: 600;
    color: {COLOR_TEXT_PRIMARY};
    letter-spacing: -0.2px;
}}

QLabel#sectionHeader {{
    font-size: 14px;
    font-weight: 600;
    color: {COLOR_TEXT_SECONDARY};
    letter-spacing: 0.5px;
}}

QLabel#subText {{
    color: {COLOR_TEXT_SECONDARY};
    font-size: 12px;
}}

QLabel#accentText {{
    color: {COLOR_ACCENT};
    font-weight: 600;
    font-size: 14px;
}}

QLabel#codeText {{
    font-family: "JetBrains Mono", "Consolas", monospace;
    color: {COLOR_TEXT_PRIMARY};
    font-size: 13px;
}}

QLabel#badge {{
    background-color: {COLOR_SURFACE_ELEVATED};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_BORDER_STRONG};
    border-radius: 2px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 500;
    font-family: "JetBrains Mono", "Consolas", monospace;
}}

QLabel#badgeGpu {{
    background-color: {COLOR_SURFACE_ACTIVE};
    color: {COLOR_ACCENT};
    border: 1px solid {COLOR_ACCENT};
    border-radius: 2px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
    font-family: "JetBrains Mono", "Consolas", monospace;
}}

/* ==========================================================================
   INPUTS (CAMPOS DE TEXTO)
   ========================================================================== */
QLineEdit {{
    background-color: {COLOR_SURFACE};
    border: 1px solid {COLOR_BORDER_STRONG};
    border-radius: 4px;
    padding: 6px 12px;
    height: 32px;
    color: {COLOR_TEXT_PRIMARY};
    font-size: 14px;
    selection-background-color: {COLOR_ACCENT};
    selection-color: {COLOR_BACKGROUND};
}}

QLineEdit:hover {{
    border: 1px solid {COLOR_TEXT_PRIMARY};
}}

QLineEdit:focus {{
    border: 1px solid {COLOR_ACCENT};
    background-color: {COLOR_SURFACE_ELEVATED};
}}

QLineEdit:read-only {{
    color: {COLOR_TEXT_SECONDARY};
    background-color: {COLOR_SURFACE};
    border: 1px solid {COLOR_BORDER_SUBTLE};
}}

QLineEdit:disabled {{
    background-color: {COLOR_SURFACE_DISABLED};
    color: {COLOR_TEXT_DISABLED};
    border: 1px solid {COLOR_SURFACE_DISABLED};
}}

/* ==========================================================================
   COMBOBOX (SELETORES)
   ========================================================================== */
QComboBox {{
    background-color: {COLOR_SURFACE};
    border: 1px solid {COLOR_BORDER_STRONG};
    border-radius: 4px;
    padding: 4px 12px;
    height: 32px;
    color: {COLOR_TEXT_PRIMARY};
    font-size: 14px;
    font-weight: 400;
}}

QComboBox:hover {{
    border: 1px solid {COLOR_TEXT_PRIMARY};
    background-color: {COLOR_SURFACE_ELEVATED};
}}

QComboBox:focus {{
    border: 1px solid {COLOR_ACCENT};
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border-left: 1px solid {COLOR_BORDER_SUBTLE};
}}

QComboBox::down-arrow {{
    width: 0;
    height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {COLOR_TEXT_PRIMARY};
    margin-right: 4px;
}}

QComboBox QAbstractItemView {{
    background-color: {COLOR_SURFACE_ELEVATED};
    border: 1px solid {COLOR_BORDER_STRONG};
    border-radius: 4px;
    selection-background-color: {COLOR_SURFACE_ACTIVE};
    selection-color: {COLOR_ACCENT};
    color: {COLOR_TEXT_PRIMARY};
    padding: 4px;
    outline: none;
}}

/* ==========================================================================
   BOTÕES (PRIMARY, SECONDARY, GHOST)
   ========================================================================== */
/* Botão Padrão / Secundário */
QPushButton {{
    background-color: {COLOR_SURFACE_ELEVATED};
    border: 1px solid {COLOR_BORDER_STRONG};
    border-radius: 4px;
    padding: 6px 16px;
    height: 32px;
    font-size: 14px;
    font-weight: 500;
    color: {COLOR_TEXT_PRIMARY};
}}

QPushButton:hover {{
    background-color: {COLOR_SURFACE_ACTIVE};
    border: 1px solid {COLOR_TEXT_PRIMARY};
}}

QPushButton:pressed {{
    background-color: {COLOR_SURFACE_DISABLED};
    border: 1px solid {COLOR_BORDER_STRONG};
}}

QPushButton:focus {{
    border: 1px solid {COLOR_ACCENT};
    outline: none;
}}

QPushButton:disabled {{
    background-color: {COLOR_SURFACE_DISABLED};
    border: 1px solid {COLOR_SURFACE_DISABLED};
    color: {COLOR_TEXT_DISABLED};
}}

/* Botão Primário de Ação (#FFAC2B) */
QPushButton#primaryBtn {{
    background-color: {COLOR_ACCENT};
    color: #1A1919;
    border: 1px solid {COLOR_ACCENT};
    font-weight: 600;
    height: 40px;
    font-size: 14px;
    border-radius: 4px;
}}

QPushButton#primaryBtn:hover {{
    background-color: {COLOR_ACCENT_HOVER};
    border-color: {COLOR_ACCENT_HOVER};
}}

QPushButton#primaryBtn:pressed {{
    background-color: {COLOR_ACCENT_PRESSED};
    border-color: {COLOR_ACCENT_PRESSED};
}}

QPushButton#primaryBtn:disabled {{
    background-color: {COLOR_SURFACE_DISABLED};
    border-color: {COLOR_SURFACE_DISABLED};
    color: {COLOR_TEXT_DISABLED};
}}

/* Botão Destrutivo / Cancelar */
QPushButton#dangerBtn {{
    background-color: {COLOR_SURFACE};
    border: 1px solid {COLOR_ERROR};
    color: {COLOR_ERROR};
    border-radius: 4px;
    height: 32px;
}}

QPushButton#dangerBtn:hover {{
    background-color: {COLOR_ERROR};
    color: {COLOR_TEXT_PRIMARY};
}}

/* ==========================================================================
   PROGRESS BAR
   ========================================================================== */
QProgressBar {{
    background-color: {COLOR_SURFACE};
    border: 1px solid {COLOR_BORDER_SUBTLE};
    border-radius: 2px;
    text-align: center;
    color: {COLOR_TEXT_PRIMARY};
    height: 12px;
    font-size: 10px;
    font-weight: 600;
}}

QProgressBar::chunk {{
    background-color: {COLOR_ACCENT};
    border-radius: 1px;
}}

/* ==========================================================================
   SCROLLBARS & DIALOGS
   ========================================================================== */
QScrollBar:vertical {{
    background-color: {COLOR_SURFACE};
    width: 8px;
    margin: 0px;
}}

QScrollBar::handle:vertical {{
    background-color: {COLOR_BORDER_STRONG};
    min-height: 20px;
    border-radius: 2px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: {COLOR_TEXT_SECONDARY};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QDialog {{
    background-color: {COLOR_SURFACE_ELEVATED};
    border: 1px solid {COLOR_BORDER_STRONG};
}}

QPlainTextEdit {{
    background-color: {COLOR_BACKGROUND};
    border: 1px solid {COLOR_BORDER_SUBTLE};
    border-radius: 4px;
    color: {COLOR_TEXT_PRIMARY};
    font-family: "JetBrains Mono", "Consolas", monospace;
    font-size: 12px;
    padding: 8px;
}}
"""
