@echo off
setlocal EnableExtensions

rem Keep the implementation in PowerShell so path validation is identical on
rem every supported Windows host.  The wrapper intentionally forwards all
rem arguments (for example --dry-run) without embedding a machine path.
set "SCRIPT_DIR=%~dp0"
if /I "%~1"=="--dry-run" goto dry_run
if /I "%~1"=="--help" goto help
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%setup_worker_env.ps1" %*
goto finish

:dry_run
shift
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%setup_worker_env.ps1" -DryRun
goto finish

:help
shift
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%setup_worker_env.ps1" -Help

:finish
set "EXIT_CODE=%ERRORLEVEL%"
endlocal & exit /b %EXIT_CODE%
