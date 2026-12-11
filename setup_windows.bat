@echo off
REM One-time setup for PlagiGuard AI on Windows (run from this folder).
python --version >nul 2>&1 || (echo Python 3.10+ is required. Install from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) & exit /b 1)
if not exist .venv (python -m venv .venv)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || exit /b 1
python -m src.download_models
echo.
echo Setup finished. Start the app with run_app.bat
