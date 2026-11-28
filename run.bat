@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem ===========================================================================
rem  Meeting-Butler launcher  (ASCII only - cmd.exe parses .bat in the OEM
rem  codepage, so non-ASCII text here breaks line parsing; keep it ASCII)
rem
rem  Usage:
rem      run.bat            start normally (no console window, log to data\logs\app.log)
rem      run.bat debug      start with console (shows errors, pauses on exit)
rem      run.bat check      environment self-check only, does not start the app
rem ===========================================================================

set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"
set "PYW=%ROOT%.venv\Scripts\pythonw.exe"
set "ENTRY=%ROOT%desktop_app.py"
set "LOGDIR=%ROOT%data\logs"
set "LOG=%LOGDIR%\app.log"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "MODE=%~1"
if /i "%MODE%"=="" set "MODE=normal"

rem ------------------------------------------------------------- environment
set "FAIL="
if not exist "%ENTRY%" (
    echo [ERROR] entry script not found: %ENTRY%
    set "FAIL=1"
)
if not exist "%PY%" (
    echo [ERROR] virtualenv interpreter not found: %PY%
    set "FAIL=1"
)
if not exist "%ROOT%.env" (
    echo [WARN] .env not found - starting with defaults
)
if defined FAIL (
    echo.
    echo Create the environment first:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)
if not exist "%LOGDIR%" mkdir "%LOGDIR%" >nul 2>&1

rem ------------------------------------------------------------- log size
rem LOGMAX = 5 MB per file, 4 files => at most ~20 MB of logs on disk.
set "LOGMAX=5242880"
set "LOGSIZE=0"
if exist "%LOG%" for %%S in ("%LOG%") do set "LOGSIZE=%%~zS"

rem ------------------------------------------------------------- check mode
if /i "%MODE%"=="check" (
    echo [CHECK] entry     : %ENTRY%
    echo [CHECK] python    : %PY%
    echo [CHECK] config    : %ROOT%.env
    echo [CHECK] log dir   : %LOGDIR%
    echo [CHECK] log size  : %LOGSIZE% bytes / rotate at %LOGMAX% bytes, keep 3 old files
    "%PY%" -c "import sys, PySide6; print(' [CHECK] version   :', sys.version.split()[0]); print(' [CHECK] PySide6   :', PySide6.__version__)"
    echo.
    echo Environment OK. Double-click run.bat to start.
    pause
    exit /b 0
)

rem ------------------------------------------------------------- debug mode
if /i "%MODE%"=="debug" (
    echo [START] debug mode - console output visible, close window to stop
    echo.
    "%PY%" "%ENTRY%"
    echo.
    echo [EXIT] code %ERRORLEVEL%
    pause
    exit /b 0
)

rem ------------------------------------------------------------- log rotation
rem app.log only grows (pythonw stdout/stderr are appended by cmd), so rotate
rem before launching: app.log -> app.log.1 -> app.log.2 -> app.log.3, oldest
rem dropped. Rotation must happen before cmd opens the redirect target, because
rem a running app holds the file open and Windows then refuses the rename.
if %LOGSIZE% GEQ %LOGMAX% call :rotate_log

rem ------------------------------------------------------------- normal start
echo [START] Meeting-Butler...
if exist "%PYW%" (
    start "" /b "%PYW%" "%ENTRY%" >> "%LOG%" 2>&1
    echo [OK] launched. If no window appears, run:  run.bat debug
) else (
    "%PY%" "%ENTRY%" >> "%LOG%" 2>&1
)
exit /b 0


:rotate_log
if exist "%LOG%.3" del /q "%LOG%.3" >nul 2>&1
if exist "%LOG%.2" move /y "%LOG%.2" "%LOG%.3" >nul 2>&1
if exist "%LOG%.1" move /y "%LOG%.1" "%LOG%.2" >nul 2>&1
move /y "%LOG%" "%LOG%.1" >nul 2>&1
echo [LOG] app.log %LOGSIZE% bytes ^> app.log.1
exit /b 0
