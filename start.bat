@echo off
echo ========================================================
echo   Million Market Lab - One Click Start
echo ========================================================

cd /d "%~dp0"

if not defined ANTHROPIC_BASE_URL (
    set "ANTHROPIC_BASE_URL=https://api.longcat.chat/anthropic"
)
if not defined ANTHROPIC_MODEL (
    set "ANTHROPIC_DEFAULT_HAIKU_MODEL=LongCat-Flash-Thinking"
    set "ANTHROPIC_DEFAULT_OPUS_MODEL=LongCat-Flash-Thinking-2601"
    set "ANTHROPIC_DEFAULT_SONNET_MODEL=LongCat-Flash-Thinking-2601"
    set "ANTHROPIC_MODEL=LongCat-Flash-Thinking-2601"
)

if exist "config.json" (
    echo [INFO] Found config.json
) else (
    echo [WARN] config.json not found
    pause
    exit /b 1
)

echo [1/3] Starting FastAPI backend...
start "Million Market Lab Backend" cmd /k "python -m uvicorn server:app --host 127.0.0.1 --port 8000"

echo [2/3] Waiting for server to start (5s)...
timeout /t 5 /nobreak >nul

echo [3/3] Opening frontend page...
start "" "http://127.0.0.1:8000"

echo.
echo ========================================================
echo   Started!
echo   Backend: http://127.0.0.1:8000
echo ========================================================
pause
