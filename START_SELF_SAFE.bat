@echo off
title SELF BRAIN V4 SPHERES - PORT 8001
setlocal EnableExtensions
cd /d "%~dp0"

echo ========================================
echo SELF backend launcher
echo Folder: %CD%
echo ========================================

if not exist ".env" (
  echo ERROR: .env not found in %CD%
  pause
  exit /b 1
)

if not exist "app_experience_memory.py" (
  echo ERROR: app_experience_memory.py not found in %CD%
  pause
  exit /b 1
)

for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do (
  if not "%%A"=="" set "%%A=%%B"
)

echo Checking backend module...
python -c "import app_experience_memory as m; print('Loaded:', m.__file__); print('FastAPI app found:', hasattr(m, 'app')); assert hasattr(m, 'app'), 'Variable app is missing'"
if errorlevel 1 (
  echo.
  echo BACKEND CHECK FAILED.
  echo Copy the correct app_experience_memory.py into this folder.
  pause
  exit /b 1
)

echo.
echo Starting SELF at http://127.0.0.1:8001/app?brain=v4-spheres
echo Press Ctrl+C to stop.
echo.
python -m uvicorn app_experience_memory:app --host 127.0.0.1 --port 8001

echo.
echo Server stopped or failed.
pause
