# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
import sys
import os

import faster_whisper
import unidic_lite

block_cipher = None

BASE_DIR = Path(os.getcwd()).resolve()

# 1. Dados estáticos e modelos essenciais
fw_assets = Path(faster_whisper.__file__).parent / "assets"
unidic_dicdir = Path(unidic_lite.__file__).parent / "dicdir"

datas = [
    (str(BASE_DIR / "ui" / "assets" / "logo.jpg"), "ui/assets"),
    (str(fw_assets), "faster_whisper/assets"),
    (str(unidic_dicdir), "unidic_lite/dicdir"),
]

# 2. Binários e DLLs do CUDA (NVIDIA) essenciais para Faster-Whisper / CTranslate2
NEEDED_CUDA_DLLS = {
    "cublas64_12.dll",
    "cublasLt64_12.dll",
    "cudnn64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_cnn64_9.dll",
}

binaries = []
site_packages = [Path(p) for p in sys.path if "site-packages" in p]
for sp in site_packages:
    nvidia_dir = sp / "nvidia"
    if nvidia_dir.exists():
        for dll in nvidia_dir.glob("*/bin/*.dll"):
            if dll.name.lower() in NEEDED_CUDA_DLLS:
                binaries.append((str(dll), "."))

hiddenimports = [
    "faster_whisper",
    "ctranslate2",
    "fugashi",
    "unidic_lite",
    "onnxruntime",
    "PySide6",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "pydantic",
    "pydantic_core",
    "httpx",
    "numpy",
    "av",
]

a = Analysis(
    ['main.py'],
    pathex=[str(BASE_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'matplotlib', 'scipy', 'notebook', 'IPython'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='CJKE_SRT_Generator-v1.0.0-Windows-x64',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # Executável GUI sem janela preta de prompt
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(BASE_DIR / "ui" / "assets" / "logo.ico"),
)
