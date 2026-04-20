@echo off
REM Start Ollama if not running (harmless no-op if already up)
start "" /B "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe" 2>nul

REM Activate venv and init DB
call .venv\Scripts\activate.bat
python -c "import sys; sys.path.insert(0, '.'); from backend.main import get_db; get_db()"
start "" http://localhost:8000
uvicorn backend.main:app --host 127.0.0.1 --port 8000
