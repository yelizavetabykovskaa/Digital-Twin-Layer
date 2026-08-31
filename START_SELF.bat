@echo off
title SELF BRAIN V4 SPHERES - PORT 8001
setlocal EnableExtensions
cd /d "%~dp0"

echo ========================================
echo SELF Experience Memory V2
echo Folder: %CD%
echo ========================================

if not exist ".env" (
  copy /Y ".env.example" ".env" >nul
  echo.
  echo Created .env. Add GEMINI_API_KEYS, GEMINI_API_KEY_PROJECTS, CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN.
  notepad ".env"
  pause
)

for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do (
  if not "%%A"=="" set "%%A=%%B"
)

echo Checking Python dependencies...
python -c "import fastapi, uvicorn, cv2, numpy; from google import genai" >nul 2>nul
if errorlevel 1 (
  echo Required packages are missing. Installing them now...
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo.
    echo ERROR: Could not install Python dependencies.
    pause
    exit /b 1
  )
)

echo Checking SELF backend...
python -c "import app_experience_memory as m; assert hasattr(m, 'app'); print('SELF backend OK:', m.app.version)"
if errorlevel 1 (
  echo.
  echo ERROR: SELF backend check failed.
  pause
  exit /b 1
)

echo.
echo Starting SELF at http://127.0.0.1:8001/app?brain=v4-spheres
echo Press Ctrl+C to stop.
echo.
start "" "http://127.0.0.1:8001/app?brain=v4-spheres"
python -m uvicorn app_experience_memory:app --host 127.0.0.1 --port 8001

echo.
echo SELF stopped.
pause
