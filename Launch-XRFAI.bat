@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The project Python environment was not found: .venv\Scripts\python.exe
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m app.webapp %*
set "XRFAI_EXIT=%ERRORLEVEL%"
if "%XRFAI_EXIT%"=="0" exit /b 0
rem Windows launchers can report an interrupt even after Python closes cleanly.
if "%XRFAI_EXIT%"=="130" exit /b 0
if "%XRFAI_EXIT%"=="-1073741510" exit /b 0
if "%XRFAI_EXIT%"=="3221225786" exit /b 0
pause
exit /b %XRFAI_EXIT%
