@echo off
setlocal EnableExtensions

rem Keep path validation and installation in PowerShell.  This wrapper only
rem translates the convenient --dry-run/--help spellings used from cmd.exe.
set "SCRIPT_DIR=%~dp0"
if /I "%~1"=="--dry-run" (
  shift
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%setup_acestep_env.ps1" -DryRun %*
  goto finish
)
if /I "%~1"=="--help" (
  shift
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%setup_acestep_env.ps1" -Help %*
  goto finish
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%setup_acestep_env.ps1" %*

:finish
set "EXIT_CODE=%ERRORLEVEL%"
endlocal & exit /b %EXIT_CODE%
