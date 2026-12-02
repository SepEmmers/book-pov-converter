@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Book POV Converter — Automated Setup (Windows)
echo ============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.11 from https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating virtual environment (.venv)...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/4] Virtual environment (.venv) already exists.
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip --quiet

echo.
echo [2/4] Detecting GPU and installing PyTorch...
where nvidia-smi >nul 2>&1
if not errorlevel 1 (
    echo   -> NVIDIA GPU detected! Installing PyTorch with CUDA 12.1 support...
    pip install torch==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121
) else (
    echo   -> No NVIDIA GPU detected. Installing CPU PyTorch...
    pip install torch==2.3.1
)
if errorlevel 1 (
    echo [ERROR] PyTorch installation failed.
    pause
    exit /b 1
)

echo.
echo [3/4] Installing coreference, spaCy, and EPUB dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)

echo.
echo [4/4] Checking Calibre (optional, needed for .azw3 / .mobi / custom covers)...
where ebook-convert >nul 2>&1
if errorlevel 1 (
    echo   [NOTE] Calibre 'ebook-convert' not found in PATH.
    echo          To convert .azw3/.mobi files or embed custom covers, install Calibre:
    echo          winget install calibre.calibre
) else (
    echo   -> Calibre ebook-convert detected!
)

echo.
echo ============================================================
echo   Setup complete! Launching Book POV Converter...
echo ============================================================
start "" ".venv\Scripts\pythonw.exe" book_pov_gui.py
pause
