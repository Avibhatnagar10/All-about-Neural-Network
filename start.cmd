@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv || goto fail
)
if not exist ".venv\neurolab-installed" (
  .venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
  echo installed>.venv\neurolab-installed
)
if not exist "node_modules\.bin\vite.cmd" (
  call npm.cmd ci || goto fail
)
call npm.cmd run build || goto fail
.venv\Scripts\python.exe launch.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Startup failed. See README.md for setup instructions.
pause
exit /b 1
