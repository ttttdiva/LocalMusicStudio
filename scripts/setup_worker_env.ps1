[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$Help,
    [string]$WorkerEnv,
    [string]$Python
)

$ErrorActionPreference = "Stop"

if ($Help) {
    @"
Usage: scripts\setup_worker_env.bat [--dry-run|--help]
       pwsh -NoProfile -File scripts/setup_worker_env.ps1 [-DryRun] [-WorkerEnv <relative-path>]

Creates the repository-relative .venv-minimax worker environment, installs
the shared dependencies, and installs the pinned MiniMax/Diffusers packages
without dependency resolution. Existing PyTorch is never replaced.
"@ | Write-Host
    exit 0
}

$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($WorkerEnv)) {
    $WorkerEnv = $env:MINIMAX_WORKER_ENV
}
if ([string]::IsNullOrWhiteSpace($WorkerEnv)) {
    $WorkerEnv = $env:MINIMAX_WORKER_ENV_PATH
}
if ([string]::IsNullOrWhiteSpace($WorkerEnv)) {
    $WorkerEnv = ".venv-minimax"
}

# Catalog values must remain portable.  Reject drive/UNC/rooted paths and
# parent traversal before resolving the directory below this checkout.
if ([IO.Path]::IsPathRooted($WorkerEnv) -or $WorkerEnv.StartsWith("/") -or $WorkerEnv.StartsWith("\")) {
    throw "Worker environment must be repository-relative: $WorkerEnv"
}
$relativeParts = $WorkerEnv -replace "\\", "/" -split "/"
if ($relativeParts -contains ".." -or $relativeParts -contains "") {
    throw "Worker environment must stay within the repository: $WorkerEnv"
}
$relative = ($relativeParts -join "/")
$environmentRoot = [IO.Path]::GetFullPath((Join-Path $root ($relative -replace "/", "\")))
$rootWithSeparator = $root.TrimEnd("\", "/") + [IO.Path]::DirectorySeparatorChar
if (-not $environmentRoot.StartsWith($rootWithSeparator, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Worker environment must stay within the repository: $WorkerEnv"
}

Write-Host "MiniMax Music 3 worker environment"
Write-Host "  repository root : $root"
Write-Host "  relative path   : $relative"
Write-Host "  absolute path   : $environmentRoot"
Write-Host "  model revision  : bd348f9c49ea3c1b39f33ace3436f8fad435f24e"
Write-Host "  Diffusers pin   : 2da7040be1a2e5f2fcbc8b985083342a308f5a86"

if ($DryRun) {
    Write-Host "Dry run: no virtualenv, packages, or files will be changed."
    Write-Host "  python -m venv $relative"
    Write-Host "  pip install --upgrade -r requirements-base.txt"
    Write-Host "  pip install --upgrade --no-deps -r requirements-worker.txt"
    Write-Host "  CUDA torch is never selected or replaced by this script."
    exit 0
}

if ([string]::IsNullOrWhiteSpace($Python)) {
    $Python = $env:PYTHON_BIN
}
if ([string]::IsNullOrWhiteSpace($Python)) {
    $pythonCommand = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $pythonCommand) {
        $Python = $pythonCommand.Source
        $pythonArgs = @("-3")
    } else {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if ($null -eq $pythonCommand) {
            throw "Python 3.10+ was not found. Set -Python or PYTHON_BIN."
        }
        $Python = $pythonCommand.Source
        $pythonArgs = @()
    }
} else {
    $pythonArgs = @()
}

if (-not (Test-Path -LiteralPath $environmentRoot)) {
    Write-Host "Creating worker virtualenv with $Python ..."
    & $Python @pythonArgs -m venv $environmentRoot
    if ($LASTEXITCODE -ne 0) { throw "python -m venv failed ($LASTEXITCODE)" }
}

$venvPython = Join-Path $environmentRoot "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    $venvPython = Join-Path $environmentRoot "bin\python"
}
if (-not (Test-Path -LiteralPath $venvPython)) {
    throw "Worker virtualenv Python executable was not created: $environmentRoot"
}

& $venvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "pip bootstrap failed ($LASTEXITCODE)" }

Write-Host "Installing non-PyTorch runtime dependencies ..."
& $venvPython -m pip install --upgrade -r (Join-Path $root "requirements-base.txt")
if ($LASTEXITCODE -ne 0) { throw "requirements-base.txt installation failed ($LASTEXITCODE)" }

$torchCheck = & $venvPython -c "import torch" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Warning "PyTorch is not installed in the worker environment. Install a CUDA-enabled wheel selected for this NVIDIA driver, then rerun this script."
    Write-Host "See https://pytorch.org/get-started/locally/"
} else {
    Write-Host "Existing PyTorch detected; it will not be replaced."
}

Write-Host "Installing pinned MiniMax/Diffusers packages without dependency resolution ..."
& $venvPython -m pip install --upgrade --no-deps -r (Join-Path $root "requirements-worker.txt")
if ($LASTEXITCODE -ne 0) { throw "requirements-worker.txt installation failed ($LASTEXITCODE)" }

Write-Host "Worker environment setup complete."
Write-Host "The control plane will launch this environment only for the code-owned MiniMax worker profile."
