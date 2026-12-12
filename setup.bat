@echo off
setlocal EnableExtensions EnableDelayedExpansion

if /I "%~1"=="/?" goto :help
if /I "%~1"=="-h" goto :help
if /I "%~1"=="--help" goto :help
set "DRY_RUN=0"
if /I "%~1"=="--dry-run" set "DRY_RUN=1"
if not "%~1"=="" if not "%~1"=="--dry-run" (
  echo [ERROR] Unknown option: %~1
  goto :help_error
)

if "%DRY_RUN%"=="1" goto :dry_run
cd /d "%~dp0"
set "ROOT=%CD%"

if not defined PYTHON (
  where py >nul 2>nul && set "PYTHON=py -3"
  if not defined PYTHON where python >nul 2>nul && set "PYTHON=python"
)
if not defined PYTHON (
  echo [ERROR] Python 3.10+ was not found. Install Python from https://www.python.org/downloads/windows/
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [setup] Creating .venv with %PYTHON% ...
  %PYTHON% -m venv .venv
  if errorlevel 1 exit /b 1
)
set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 exit /b 1

rem Install web/audio dependencies with normal resolution. requirements-base.txt
rem intentionally contains no torch package.
echo [setup] Installing non-PyTorch runtime dependencies ...
"%VENV_PY%" -m pip install --upgrade -r requirements-base.txt
if errorlevel 1 exit /b 1

rem Never choose, replace, or downgrade PyTorch here. Install the pinned ML
rem packages without dependency resolution in either case; requirements-base
rem already supplied their non-torch dependencies. This keeps an existing
rem CUDA wheel untouched and prevents pip from pulling a CPU wheel.
"%VENV_PY%" -c "import torch" >nul 2>nul
if errorlevel 1 (
  echo [setup] PyTorch is not installed in this venv.
  echo [setup] Installing Diffusers/Transformers/Accelerate without pulling a torch wheel ...
  echo [ACTION REQUIRED] Install a CUDA-enabled PyTorch wheel selected for your NVIDIA driver:
  echo                 https://pytorch.org/get-started/locally/
  echo                 Then rerun setup.bat.
) else (
  echo [setup] Existing PyTorch detected; it will not be replaced.
)
"%VENV_PY%" -m pip install --upgrade --no-deps -r requirements.txt
if errorlevel 1 exit /b 1

where npm >nul 2>nul
if errorlevel 1 (
  echo [ERROR] npm was not found. Install Node.js 20+ and rerun setup.bat.
  exit /b 1
)
if exist "frontend\package-lock.json" (
  call npm --prefix frontend ci
) else (
  call npm --prefix frontend install
)
if errorlevel 1 exit /b 1
call npm --prefix frontend run build
if errorlevel 1 exit /b 1

"%VENV_PY%" scripts\check_environment.py
if errorlevel 1 echo [WARN] Environment diagnostic could not complete; see output above.
echo.
echo Setup complete. Start with start.bat, then open http://127.0.0.1:8000
goto :complete

:dry_run
echo MiniMax Music 3 setup dry run (no files, venv, or packages will be changed)
echo   Python venv      : .venv
echo   Base dependencies: requirements-base.txt (normal resolution, no torch)
echo   ML dependencies  : requirements.txt with --no-deps
echo   Frontend         : npm --prefix frontend install/ci, then npm run build
echo   CUDA torch       : never selected or replaced; install explicitly from pytorch.org
goto :complete

:help
echo Usage: setup.bat [--help^|/?^|--dry-run]
echo.
echo Creates .venv, installs non-PyTorch dependencies, installs the pinned
echo Diffusers/Transformers/Accelerate packages without dependency resolution,
echo and builds the frontend. Existing PyTorch is never replaced or downgraded.
echo.
echo   --dry-run   Print planned actions without creating a venv or installing anything.
goto :complete

:help_error
echo.
echo Run setup.bat --help for usage.
exit /b 2

:complete
endlocal
exit /b 0
