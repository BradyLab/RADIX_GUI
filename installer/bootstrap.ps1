<#
  RADIX first-run setup, run by the installer (and by the "Repair RADIX" shortcut).

  Creates a private Python environment under <InstallDir>\venv with uv, installs the
  pinned PyTorch (CUDA build if an NVIDIA GPU is present, CPU otherwise) and
  requirements.txt, and downloads the trained model from the GitHub release.
  Safe to re-run: finished steps are skipped or are no-ops.

  Pins and URLs live in installer\runtime.json (keep in sync with install.bat).
#>
param(
    [string]$InstallDir = (Split-Path -Parent $PSScriptRoot),
    [switch]$NoPause
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is far faster without it
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$stateDir = Join-Path $env:LOCALAPPDATA 'RADIX'
New-Item -ItemType Directory -Force -Path $stateDir | Out-Null
$logPath = Join-Path $stateDir 'install.log'
Start-Transcript -Path $logPath -Append | Out-Null

function Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }

# Native tools (uv) write progress to stderr; Windows PowerShell 5.1 would turn that
# into a terminating error under 'Stop', so run them with 'Continue' and check exit
# codes. Output is echoed with Write-Host so it lands in the transcript/log and
# cannot leak into the function's return value (the exit code).
function Invoke-Native([scriptblock]$cmd) {
    $ErrorActionPreference = 'Continue'
    & $cmd 2>&1 | ForEach-Object { Write-Host "$_" }
    return $LASTEXITCODE
}

function Invoke-Checked([string]$what, [scriptblock]$cmd, [int]$Attempts = 2) {
    for ($i = 1; $i -le $Attempts; $i++) {
        $code = Invoke-Native $cmd
        if ($code -eq 0) { return }
        if ($i -lt $Attempts) {
            Write-Host "$what failed (exit code $code); retrying in 5 seconds..." -ForegroundColor Yellow
            Start-Sleep -Seconds 5
        }
    }
    throw "$what failed (exit code $code)."
}

function Get-VerifiedFile([string]$Url, [string]$Dest, [string]$Sha256) {
    if ((Test-Path $Dest) -and ((Get-FileHash $Dest -Algorithm SHA256).Hash -eq $Sha256.ToUpper())) {
        Write-Host "Already downloaded and verified: $Dest"
        return
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Dest) | Out-Null
    $tmp = "$Dest.part"
    for ($i = 1; $i -le 3; $i++) {
        try {
            Write-Host "Downloading $Url (attempt $i of 3)"
            Invoke-WebRequest -Uri $Url -OutFile $tmp -UseBasicParsing
            $got = (Get-FileHash $tmp -Algorithm SHA256).Hash
            if ($got -ne $Sha256.ToUpper()) { throw "checksum mismatch (expected $Sha256, got $got)" }
            Move-Item -Force $tmp $Dest
            return
        } catch {
            Remove-Item -Force $tmp -ErrorAction SilentlyContinue
            if ($i -eq 3) { throw "Could not download ${Url}: $_" }
            Start-Sleep -Seconds (5 * $i)
        }
    }
}

try {
    $rt = Get-Content (Join-Path $PSScriptRoot 'runtime.json') -Raw | ConvertFrom-Json
    $venv = Join-Path $InstallDir 'venv'
    $py = Join-Path $venv 'Scripts\python.exe'
    $uv = Join-Path $InstallDir 'tools\uv.exe'
    if (-not (Test-Path $uv)) { throw "uv.exe not found at $uv (the installer is incomplete)." }

    # Keep everything uv downloads inside the install folder so uninstall removes it.
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $InstallDir 'python'
    $env:UV_CACHE_DIR = Join-Path $InstallDir 'uv-cache'
    $env:UV_PYTHON_PREFERENCE = 'only-managed'
    $env:UV_LINK_MODE = 'copy'

    Step "Creating Python $($rt.python) environment"
    $haveVersion = if (Test-Path $py) { & $py -c "import platform; print(platform.python_version())" } else { '' }
    if ($haveVersion -eq $rt.python) {
        Write-Host "Environment already exists (Python $haveVersion)."
    } else {
        if (Test-Path $venv) { Remove-Item -Recurse -Force $venv }
        Invoke-Checked 'Creating the Python environment' {
            if ((Test-Path $venv) -and -not (Test-Path $py)) { Remove-Item -Recurse -Force $venv }
            & $uv venv $venv --python $rt.python
        }
    }

    $torchPins = @("torch==$($rt.torch)", "torchvision==$($rt.torchvision)", "torchaudio==$($rt.torchaudio)")
    $haveGpu = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
    Step $(if ($haveGpu) { 'Installing PyTorch (NVIDIA GPU detected, CUDA build; large download)' }
           else { 'Installing PyTorch (no NVIDIA GPU detected, CPU build)' })
    $installed = $false
    if ($haveGpu) {
        $code = Invoke-Native { & $uv pip install --python $py @torchPins --index-url $rt.cuda_index_url }
        if ($code -eq 0) { $installed = $true }
        else { Write-Host "CUDA PyTorch install failed - falling back to CPU-only PyTorch." -ForegroundColor Yellow }
    }
    if (-not $installed) {
        Invoke-Checked 'Installing PyTorch' { & $uv pip install --python $py @torchPins }
    }

    Step 'Installing RADIX dependencies'
    Invoke-Checked 'Installing dependencies' {
        & $uv pip install --python $py -r (Join-Path $InstallDir 'requirements.txt')
    }

    Step 'Downloading the trained RADIX model'
    $modelDir = Join-Path $InstallDir 'model'
    Get-VerifiedFile $rt.model.url (Join-Path $modelDir $rt.model.filename) $rt.model.sha256

    Step 'Checking the installation'
    Invoke-Checked 'Import check' {
        & $py -c "import torch, streamlit, cellpose; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
    }

    Write-Host ""
    Write-Host "RADIX is ready." -ForegroundColor Green
    Stop-Transcript | Out-Null
    exit 0
} catch {
    Write-Host ""
    Write-Host "RADIX setup failed: $_" -ForegroundColor Red
    Write-Host "Check your internet connection and run 'Repair RADIX' from the Start menu." -ForegroundColor Red
    Write-Host "Details were saved to $logPath"
    Stop-Transcript | Out-Null
    if (-not $NoPause) { Read-Host 'Press Enter to close' | Out-Null }
    exit 1
}
