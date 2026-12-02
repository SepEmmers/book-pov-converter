@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" book_pov_gui.py
) else (
    start "" pythonw book_pov_gui.py
)
