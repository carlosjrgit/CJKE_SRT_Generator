"""
Configuração central de logging com suporte a arquivo rotativo e repasse para a interface PySide6.
"""

from logging.handlers import RotatingFileHandler
from pathlib import Path
import logging
import sys

from core.config import CONFIG

# Formato padrão limpo e detalhado
LOG_FORMAT = "%(asctime)s [%(levelname)s] [%(name)s]: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class LogEmitter:
    """Singleton/Dispatcher para envio de logs à UI thread."""
    _callbacks: list = []

    @classmethod
    def register_callback(cls, cb):
        if cb not in cls._callbacks:
            cls._callbacks.append(cb)

    @classmethod
    def unregister_callback(cls, cb):
        if cb in cls._callbacks:
            cls._callbacks.remove(cb)

    @classmethod
    def emit(cls, record: logging.LogRecord):
        msg = f"[{record.levelname}] {record.getMessage()}"
        for cb in cls._callbacks:
            try:
                cb(msg, record.levelno)
            except Exception:
                pass


class UILogHandler(logging.Handler):
    """Handler customizado que encaminha registros de log para ouvintes da UI."""
    def emit(self, record: logging.LogRecord):
        LogEmitter.emit(record)


def setup_logging(log_level: int = logging.INFO) -> logging.Logger:
    """Inicializa os handlers de log na inicialização da aplicação."""
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Evitar duplicação se já configurado
    if root_logger.handlers:
        return root_logger

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # Handler de console (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)
    root_logger.addHandler(console_handler)

    # Handler de arquivo rotativo (máx 10 MB, 3 backups)
    try:
        log_file = CONFIG.logs_dir / "gerador_srt.log"
        file_handler = RotatingFileHandler(
            str(log_file),
            maxBytes=10 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.DEBUG)  # Salvar tudo no arquivo
        root_logger.addHandler(file_handler)
    except Exception as e:
        print(f"Aviso: Não foi possível criar log em arquivo: {e}")

    # Handler para repassar para a UI
    ui_handler = UILogHandler()
    ui_handler.setLevel(log_level)
    root_logger.addHandler(ui_handler)

    logger = logging.getLogger("GeradorSRT")
    logger.info(f"=== Inicializando GeradorSRT v{CONFIG.app_version} ===")
    return logger
