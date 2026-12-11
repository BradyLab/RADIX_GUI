<#
  Build dist\RADIX_Setup_v<Version>.exe

    .\build_installer.ps1 -Version 0.2.0

  Needs Inno Setup 6 or 7 (https://jrsoftware.org/isdl.php, or: choco install innosetup).
  Downloads the pinned uv.exe from installer\runtime.json (checksum-verified) and
  bundles it; PyTorch, the dependencies and the model are fetched on the user's
  machine by installer\bootstrap.ps1.

  Optional: put installer\radix.ico in place to brand the installer and shortcuts.

  Code signing (optional): set RADIX_SIGNTOOL to a full signtool command line, e.g.
    $env:RADIX_SIGNTOOL = 'signtool.exe sign /fd SHA256 /a /tr http://timestamp.digicert.com /td SHA256 $f'
  and the installer is signed with it ($f is replaced with the file path).
#>
param(
    [string]$Version = '0.1.0',
    [string]$Iscc = ''
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Set-Location $PSScriptRoot

$rt = Get-Content installer\runtime.json -Raw | ConvertFrom-Json

# -- uv.exe -------------------------------------------------------------------------
New-Item -ItemType Directory -Force build | Out-Null
$uvExe = Join-Path $PSScriptRoot 'build\uv.exe'
$uvStamp = Join-Path $PSScriptRoot 'build\uv.version'
if (-not ((Test-Path $uvExe) -and (Test-Path $uvStamp) -and ((Get-Content $uvStamp -Raw).Trim() -eq $rt.uv.sha256))) {
    $zip = Join-Path $PSScriptRoot 'build\uv.zip'
    Write-Host "Downloading uv $($rt.uv.version)"
    Invoke-WebRequest -Uri $rt.uv.url -OutFile $zip -UseBasicParsing
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $rt.uv.sha256.ToUpper()) {
        throw 'uv download failed its SHA256 check.'
    }
    Expand-Archive -Force $zip (Join-Path $PSScriptRoot 'build\uv-extract')
    Copy-Item (Get-ChildItem -Recurse (Join-Path $PSScriptRoot 'build\uv-extract') -Filter uv.exe | Select-Object -First 1).FullName $uvExe -Force
    Set-Content $uvStamp $rt.uv.sha256
}

# -- Inno Setup ---------------------------------------------------------------------
if (-not $Iscc) {
    $candidates = @(
        (Get-Command iscc.exe -ErrorAction SilentlyContinue).Source,
        "$env:LOCALAPPDATA\Programs\Inno Setup 7\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
        "${env:ProgramFiles(x86)}\Inno Setup 7\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 7\ISCC.exe"
    ) | Where-Object { $_ -and (Test-Path $_) }
    $Iscc = $candidates | Select-Object -First 1
}
if (-not $Iscc) { throw 'Inno Setup 6 not found. Install it (choco install innosetup) or pass -Iscc <path>.' }

$isccArgs = @("/DAppVersion=$Version")
if ($env:RADIX_SIGNTOOL) {
    $isccArgs += "/Sradix=$($env:RADIX_SIGNTOOL)"
    $isccArgs += '/DSign'
}
Write-Host "Compiling installer with $Iscc"
& $Iscc @isccArgs installer\radix.iss
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed (exit code $LASTEXITCODE)." }
Write-Host "Built: dist\RADIX_Setup_v$Version.exe" -ForegroundColor Green
