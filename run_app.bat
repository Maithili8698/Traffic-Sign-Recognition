@echo off
cd /d "%~dp0"

if not exist ".\venv\Scripts\python.exe" (
    echo Could not find the project virtual environment at .\venv.
    echo Create it with: python -m venv venv
    pause
    exit /b 1
)

".\venv\Scripts\python.exe" -m streamlit run ".\app\app.py" --server.headless false
if errorlevel 1 pause
