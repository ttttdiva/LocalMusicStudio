@echo off
setlocal DisableDelayedExpansion
if "%~1"=="" (
    echo Drag and drop one or more audio/video files onto this BAT file.
    pause
    exit /b 1
)
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -B "%~dp0scripts\music_production\prepare_astra_video.py" -- %*
) else (
    python -B "%~dp0scripts\music_production\prepare_astra_video.py" -- %*
)
set "result=%ERRORLEVEL%"
echo.
echo Output: "%~dp0outputs\astra-input"
pause
exit /b %result%
