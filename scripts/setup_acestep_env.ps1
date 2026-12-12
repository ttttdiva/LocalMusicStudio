[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$Help,
    [switch]$CheckModels,
    [string]$WorkerEnv,
    [string]$SourceDir,
    [string]$Python
)

$ErrorActionPreference = "Stop"

$SourceUrl = "https://github.com/ACE-Step/ACE-Step-1.5.git"
$SourceRevision = "dce621408bee8c31b4fcf4811682eb9359e1bc94"
$XlModelId = "ACE-Step/acestep-v15-xl-sft"
$XlModelRevision = "d06de46b4622f781cf07f4a013a67d591ca52819"
$LmModelId = "ACE-Step/acestep-5Hz-lm-4B"
$LmModelRevision = "0a3ec94b557aea7d508da38b31cfe7341f6ff737"

function Show-Usage {
    @"
Usage: scripts\setup_acestep_env.bat [--dry-run|--help]
       pwsh -NoProfile -File scripts/setup_acestep_env.ps1 [-DryRun]
           [-CheckModels] [-WorkerEnv <relative-path>]
           [-SourceDir <relative-path>] [-Python <interpreter>]

Creates the repository-relative .venv-acestep environment, checks out the
code-owned ACE-Step source revision, and installs the native PyTorch worker
packages.  Existing PyTorch is never selected, replaced, or downgraded.

The setup is dependency-only: model weights are never downloaded.  Use
-CheckModels when local XL and LM directories must already exist.
"@ | Write-Host
}

if ($Help) {
    Show-Usage
    exit 0
}

$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path

function Resolve-RepoRelativePath {
    param(
        [Parameter(Mandatory = $true)][string]$Value,
        [Parameter(Mandatory = $true)][string]$Label
    )

    if ([string]::IsNullOrWhiteSpace($Value)) {
        throw "$Label must not be empty."
    }
    $normalized = $Value -replace "\\", "/"
    if ([IO.Path]::IsPathRooted($Value) -or $normalized.StartsWith("/") -or $normalized.StartsWith("//")) {
        throw "$Label must be repository-relative: $Value"
    }
    $parts = $normalized.Split("/")
    if (($parts | Where-Object { $_ -eq "" -or $_ -eq "." -or $_ -eq ".." }).Count -gt 0) {
        throw "$Label must stay below the repository and may not contain . or .. segments: $Value"
    }
    $candidate = [IO.Path]::GetFullPath((Join-Path $root ($normalized -replace "/", [IO.Path]::DirectorySeparatorChar)))
    $rootWithSeparator = $root.TrimEnd("\", "/") + [IO.Path]::DirectorySeparatorChar
    if (-not $candidate.StartsWith($rootWithSeparator, [StringComparison]::OrdinalIgnoreCase)) {
        throw "$Label must stay below the repository: $Value"
    }
    return [PSCustomObject]@{
        Relative = $normalized
        FullPath = $candidate
    }
}

if ([string]::IsNullOrWhiteSpace($WorkerEnv)) {
    $WorkerEnv = $env:ACESTEP_WORKER_ENV
}
if ([string]::IsNullOrWhiteSpace($WorkerEnv)) {
    $WorkerEnv = $env:ACESTEP_WORKER_ENV_PATH
}
if ([string]::IsNullOrWhiteSpace($WorkerEnv)) {
    $WorkerEnv = ".venv-acestep"
}
$workerPath = Resolve-RepoRelativePath -Value $WorkerEnv -Label "ACE-Step worker environment"

if ([string]::IsNullOrWhiteSpace($SourceDir)) {
    $SourceDir = $env:ACESTEP_SOURCE_DIR
}
if ([string]::IsNullOrWhiteSpace($SourceDir)) {
    # .cache/ is already ignored by this repository and keeps a checkout of
    # upstream code out of the tracked application tree.
    $SourceDir = ".cache/acestep-source"
}
$sourcePath = Resolve-RepoRelativePath -Value $SourceDir -Label "ACE-Step source checkout"

$defaultModelRoot = Join-Path $root "models\ACE-Step1.5"
$xlModelPath = $env:ACESTEP_XL_MODEL_PATH
if ([string]::IsNullOrWhiteSpace($xlModelPath)) {
    $xlModelPath = Join-Path $defaultModelRoot "acestep-v15-xl-sft"
}
$lmModelPath = $env:ACESTEP_LM_MODEL_PATH
if ([string]::IsNullOrWhiteSpace($lmModelPath)) {
    $lmModelPath = Join-Path $defaultModelRoot "acestep-5Hz-lm-4B"
}

Write-Host "ACE-Step 1.5 worker environment"
Write-Host "  repository root : $root"
Write-Host "  worker path     : $($workerPath.Relative)"
Write-Host "  source path     : $($sourcePath.Relative)"
Write-Host "  source revision : $SourceRevision"
Write-Host "  XL model        : $XlModelId"
Write-Host "  XL revision     : $XlModelRevision"
Write-Host "  XL local path   : $xlModelPath"
Write-Host "  LM model        : $LmModelId"
Write-Host "  LM revision     : $LmModelRevision"
Write-Host "  LM backend      : pt (PyTorch native)"

if ($DryRun) {
    Write-Host "Dry run: no virtualenv, source checkout, packages, or model files will be changed."
    Write-Host "  python -m venv $($workerPath.Relative)"
    Write-Host "  git clone $SourceUrl $($sourcePath.Relative)"
    Write-Host "  git -C $($sourcePath.Relative) checkout --detach $SourceRevision"
    Write-Host "  pip install --upgrade --no-deps -r requirements-acestep-worker.txt"
    Write-Host "  pip install --upgrade --no-deps -e $($sourcePath.Relative)"
    Write-Host "  ACESTEP_LM_BACKEND=pt"
    Write-Host "  Model download: never performed by this script."
    exit 0
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$Description
    )
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Description failed with exit code $LASTEXITCODE."
    }
}

if ([string]::IsNullOrWhiteSpace($Python)) {
    $Python = $env:PYTHON_BIN
}
if ([string]::IsNullOrWhiteSpace($Python)) {
    $pythonCommand = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $pythonCommand) {
        $Python = $pythonCommand.Source
        $pythonArgs = @("-3.12")
    } else {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if ($null -eq $pythonCommand) {
            $pythonCommand = Get-Command python3 -ErrorAction SilentlyContinue
        }
        if ($null -eq $pythonCommand) {
            throw "Python 3.11 or 3.12 was not found. Set -Python or PYTHON_BIN."
        }
        $Python = $pythonCommand.Source
        $pythonArgs = @()
    }
} else {
    $pythonArgs = @()
}

$versionText = (& $Python @pythonArgs -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null).Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($versionText)) {
    throw "Unable to execute the selected Python interpreter: $Python"
}
$versionParts = $versionText.Split(".")
$pythonMajor = [int]$versionParts[0]
$pythonMinor = [int]$versionParts[1]
if ($pythonMajor -ne 3 -or $pythonMinor -lt 11 -or $pythonMinor -ge 13) {
    throw "ACE-Step 1.5 requires Python 3.11 or 3.12; selected interpreter reports $versionText."
}

$environmentRoot = $workerPath.FullPath
if (-not (Test-Path -LiteralPath $environmentRoot)) {
    Write-Host "Creating ACE-Step worker virtualenv with $Python ..."
    Invoke-Checked -FilePath $Python -Arguments ($pythonArgs + @("-m", "venv", $environmentRoot)) -Description "python -m venv"
}

$venvPython = Join-Path $environmentRoot "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    $venvPython = Join-Path $environmentRoot "bin\python"
}
if (-not (Test-Path -LiteralPath $venvPython)) {
    throw "ACE-Step worker virtualenv Python executable was not created: $environmentRoot"
}

$venvVersionText = (& $venvPython -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null).Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($venvVersionText)) {
    throw "Unable to execute the ACE-Step virtualenv interpreter: $venvPython"
}
$venvParts = $venvVersionText.Split(".")
if ([int]$venvParts[0] -ne 3 -or [int]$venvParts[1] -lt 11 -or [int]$venvParts[1] -ge 13) {
    throw "ACE-Step virtualenv must use Python 3.11 or 3.12; found $venvVersionText. Remove $environmentRoot and rerun."
}

Invoke-Checked -FilePath $venvPython -Arguments @("-m", "pip", "install", "--upgrade", "pip", "setuptools<72", "wheel") -Description "pip bootstrap"

$requirementsPath = Join-Path $root "requirements-acestep-worker.txt"
if (-not (Test-Path -LiteralPath $requirementsPath)) {
    throw "ACE-Step requirements manifest is missing: $requirementsPath"
}

Write-Host "Installing ACE-Step worker dependencies without dependency resolution ..."
Invoke-Checked -FilePath $venvPython -Arguments @("-m", "pip", "install", "--upgrade", "--no-deps", "-r", $requirementsPath) -Description "requirements-acestep-worker.txt installation"

$gitCommand = Get-Command git -ErrorAction SilentlyContinue
if ($null -eq $gitCommand) {
    throw "git is required to fetch the pinned ACE-Step source revision."
}
$git = $gitCommand.Source

if (-not (Test-Path -LiteralPath $sourcePath.FullPath)) {
    $sourceParent = Split-Path -Parent $sourcePath.FullPath
    New-Item -ItemType Directory -Force -Path $sourceParent | Out-Null
    Invoke-Checked -FilePath $git -Arguments @("clone", "--filter=blob:none", "--no-checkout", $SourceUrl, $sourcePath.FullPath) -Description "ACE-Step source clone"
} elseif (-not (Test-Path -LiteralPath (Join-Path $sourcePath.FullPath ".git"))) {
    throw "ACE-Step source path exists but is not a git checkout: $($sourcePath.FullPath)"
} else {
    $dirty = (& $git "-C" $sourcePath.FullPath "status" "--porcelain").Trim()
    if (-not [string]::IsNullOrWhiteSpace($dirty)) {
        throw "ACE-Step source checkout has local changes; refusing to overwrite it: $($sourcePath.FullPath)"
    }
}

Invoke-Checked -FilePath $git -Arguments @("-C", $sourcePath.FullPath, "fetch", "--depth", "1", "origin", $SourceRevision) -Description "ACE-Step source fetch"
Invoke-Checked -FilePath $git -Arguments @("-C", $sourcePath.FullPath, "checkout", "--detach", "--force", $SourceRevision) -Description "ACE-Step source checkout"
$actualRevision = (& $git "-C" $sourcePath.FullPath "rev-parse" "HEAD").Trim()
if ($actualRevision -cne $SourceRevision) {
    throw "ACE-Step source revision mismatch: expected $SourceRevision, got $actualRevision"
}

# The source package's own metadata contains optional ML extras.  --no-deps
# keeps this editable install from selecting a second ML stack; all runtime
# packages are installed explicitly from requirements-acestep-worker.txt.
$previousBackend = $env:ACESTEP_LM_BACKEND
$env:ACESTEP_LM_BACKEND = "pt"
try {
    Invoke-Checked -FilePath $venvPython -Arguments @("-m", "pip", "install", "--upgrade", "--no-deps", "-e", $sourcePath.FullPath) -Description "ACE-Step editable source installation"
} finally {
    if ($null -eq $previousBackend) {
        Remove-Item Env:ACESTEP_LM_BACKEND -ErrorAction SilentlyContinue
    } else {
        $env:ACESTEP_LM_BACKEND = $previousBackend
    }
}

$torchVersion = $null
$torchProbeExit = 0
try {
    # PowerShell treats a native process writing a traceback to stderr as a
    # terminating error under ErrorActionPreference=Stop.  Probe PyTorch in a
    # nested try so the intentionally optional torch install can degrade to a
    # warning instead of aborting the otherwise successful environment setup.
    $torchOutput = (& $venvPython -c "import torch; print(torch.__version__)" 2>&1 | Out-String).Trim()
    $torchProbeExit = $LASTEXITCODE
    if ($torchProbeExit -eq 0 -and -not [string]::IsNullOrWhiteSpace($torchOutput)) {
        $torchVersion = $torchOutput
    }
} catch {
    $torchProbeExit = 1
}
if ($torchProbeExit -ne 0 -or [string]::IsNullOrWhiteSpace($torchVersion)) {
    Write-Warning "PyTorch is not installed in $venvPython. Install a CUDA-enabled wheel selected for the local driver, then rerun this script."
    Write-Host "See https://pytorch.org/get-started/locally/"
} else {
    Write-Host "Existing PyTorch detected ($torchVersion); it was not replaced."
}

$modelChecks = @(
    [PSCustomObject]@{ Name = "XL DiT"; Id = $XlModelId; Revision = $XlModelRevision; Path = $xlModelPath },
    [PSCustomObject]@{ Name = "4B LM"; Id = $LmModelId; Revision = $LmModelRevision; Path = $lmModelPath }
)
$missingModels = @($modelChecks | Where-Object { -not (Test-Path -LiteralPath $_.Path -PathType Container) })
if ($missingModels.Count -gt 0) {
    foreach ($model in $missingModels) {
        $message = "$($model.Name) model is not present at '$($model.Path)' (expected revision $($model.Revision)); setup never downloads model weights."
        if ($CheckModels) {
            throw $message
        }
        Write-Warning $message
    }
}

Write-Host "ACE-Step worker environment setup complete."
Write-Host "  source revision verified: $actualRevision"
Write-Host "  runtime environment     : $($workerPath.Relative)"
Write-Host "  LM backend              : pt"
Write-Host "The control plane launches only the code-owned ACE-Step worker profile."
