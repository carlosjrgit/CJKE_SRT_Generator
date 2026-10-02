@echo off
chcp 65001 >nul
title CJKE SRT Generator (Modo Desenvolvimento)

cd /d "%~dp0"

echo =====================================================
echo   Iniciando CJKE SRT Generator em Modo Desenvolvimento
echo =====================================================
echo.

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        set "PYTHON_EXE=python"
    ) else (
        echo [ERRO] Python nao foi encontrado no sistema nem na pasta .venv.
        echo Por favor, instale o Python ou configure o ambiente virtual .venv.
        pause
        exit /b 1
    )
)

"%PYTHON_EXE%" main.py %*

if %ERRORLEVEL% neq 0 (
    echo.
    echo [AVISO] O programa encerrou com codigo de erro %ERRORLEVEL%.
    pause
)
