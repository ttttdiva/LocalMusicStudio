@echo off
setlocal EnableExtensions

if /I "%~1"=="/?" goto :help
if /I "%~1"=="-h" goto :help
if /I "%~1"=="--help" goto :help
if /I "%~1"=="--dry-run" goto :dry_run
if not "%~1"=="" (
  echo [ERROR] Unknown option: %~1
  goto :help_error
)

cd /d "%~dp0"
set "ROOT=%CD%"
set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
  echo [ERROR] .venv is missing. Run setup.bat first.
  exit /b 1
)
set "HOST=%MINIMAX_HOST%"
if not defined HOST set "HOST=127.0.0.1"
set "PORT=%MINIMAX_PORT%"
if not defined PORT set "PORT=8000"
echo Starting MiniMax Music 3 WebUI at http://%HOST%:%PORT%
start "MiniMax Music 3 server" /D "%ROOT%" "%VENV_PY%" "%ROOT%\scripts\launch_server.py"
set /a ATTEMPTS=0
:wait_health
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 -Uri 'http://%HOST%:%PORT%/api/health'; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if %ERRORLEVEL%==0 goto :open_browser
set /a ATTEMPTS+=1
if %ATTEMPTS% GEQ 60 (
  echo [ERROR] Server did not become healthy within 60 seconds. Check the server window for errors.
  exit /b 1
)
timeout /t 1 /nobreak >nul
goto :wait_health
:open_browser
start "" "http://%HOST%:%PORT%"
echo The server is running in a separate window. Close that window to stop it.
goto :complete

:dry_run
echo MiniMax Music 3 start dry run (no server/browser will be started)
echo   command: .venv\Scripts\python.exe scripts\launch_server.py
goto :complete

:help
echo Usage: start.bat [--help^|/?^|--dry-run]
echo.
echo Starts the local FastAPI WebUI and opens its browser URL.
echo   --dry-run   Print the launch command without requiring .venv or starting anything.
goto :complete

:help_error
echo.
echo Run start.bat --help for usage.
exit /b 2

:complete
endlocal
exit /b 0
