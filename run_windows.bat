@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
    echo [2/3] Installing dependencies...
    .\.venv\Scripts\pip.exe install -r requirements.txt
)

echo [3/3] Starting MedScreen AI (make sure LM Studio Local Server is running on http://localhost:1234/v1)...
.\.venv\Scripts\streamlit.exe run app.py
pause
