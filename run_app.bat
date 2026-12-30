@echo off
rem Food Inspection Agent: start the web app and open it in the browser.
rem Needs Ollama running with qwen3-vl:8b-instruct, and the vlm-env next door.
setlocal
cd /d "%~dp0"
set "PY=%~dp0..\VLM\vlm-env\python.exe"
if not exist "%PY%" (
  echo Could not find %PY%
  pause
  exit /b 1
)
set PYTHONIOENCODING=utf-8
if "%FOOD_AGENT_PORT%"=="" set FOOD_AGENT_PORT=8600
start "" "http://127.0.0.1:%FOOD_AGENT_PORT%"
"%PY%" server.py
pause
