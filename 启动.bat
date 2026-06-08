@echo off
chcp 65001 >nul
title My Second Brain

echo ==============================================
echo   My Second Brain - Private Knowledge Base
echo ==============================================
echo.

:: Detect Python (Windows: py > python)
set PYTHON_CMD=
where py >nul 2>nul
if %errorlevel% equ 0 (
    set PYTHON_CMD=py
) else (
    where python >nul 2>nul
    if %errorlevel% equ 0 (
        set PYTHON_CMD=python
    ) else (
        echo [ERROR] Python not found.
        echo   Download: https://www.python.org/downloads/
        echo   Check "Add Python to PATH" during install.
        echo.
        pause
        exit /b 1
    )
)

echo [OK] Python: %PYTHON_CMD%
echo.

:: Launch (app.py auto-installs missing deps)
echo [STARTING] Launching application...
echo.
%PYTHON_CMD% app.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Launch failed.
    pause
)
