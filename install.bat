@echo off
:: ============================================================
::  RADIX - one-time environment setup
::  Run this once on a new machine, then use start_RADIX.bat
:: ============================================================

set REPO_DIR=%~dp0
set ENV_NAME=radix

echo.
echo  RADIX - Installing environment...
echo  This will take a few minutes on first run.
echo.

:: -- Find conda --------------------------------------------------
set CONDA_EXE=
if exist "%USERPROFILE%\miniconda3\Scripts\conda.exe" set CONDA_EXE=%USERPROFILE%\miniconda3\Scripts\conda.exe
if exist "%USERPROFILE%\anaconda3\Scripts\conda.exe"  set CONDA_EXE=%USERPROFILE%\anaconda3\Scripts\conda.exe
if exist "C:\ProgramData\miniconda3\Scripts\conda.exe" set CONDA_EXE=C:\ProgramData\miniconda3\Scripts\conda.exe
if exist "C:\ProgramData\anaconda3\Scripts\conda.exe"  set CONDA_EXE=C:\ProgramData\anaconda3\Scripts\conda.exe

if "%CONDA_EXE%"=="" (
    echo  ERROR: conda not found. Please install Miniconda first:
    echo  https://www.anaconda.com/download/success
    pause
    exit /b 1
)

echo  Found conda: %CONDA_EXE%

:: -- Accept Anaconda's Terms of Service for the default channels --
:: -- Newer conda versions refuse to install anything from the -----
:: -- defaults channels until this is accepted; without it, the ----
:: -- next step fails with a ToS/certificate-looking error. Older ---
:: -- conda versions don't have the "tos" command at all, so -------
:: -- failures here are silently ignored (best-effort, non-fatal). --
call "%CONDA_EXE%" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main   >nul 2>nul
call "%CONDA_EXE%" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r      >nul 2>nul
call "%CONDA_EXE%" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2  >nul 2>nul

:: -- Create environment (skip if it already exists) ---------------
:: -- Pinned to the exact Python version this was tested against. --
set PYTHON_VERSION=3.14.10
:: Any 3.14.x is accepted in an existing environment (keep in sync with PYTHON_VERSION).
set REQUIRED_PY=3.14
call "%CONDA_EXE%" env list | findstr /R /C:"^%ENV_NAME% " >nul
if errorlevel 1 (
    :: --override-channels -c conda-forge avoids Anaconda's defaults
    :: channels entirely, so the ToS gate never comes up regardless of
    :: whether the "tos accept" calls above worked on this conda version.
    call "%CONDA_EXE%" create -n %ENV_NAME% --override-channels -c conda-forge python=%PYTHON_VERSION% -y
    if errorlevel 1 goto :error
) else (
    echo  Environment "%ENV_NAME%" already exists - checking its Python version.
)

:: -- Check the environment's Python version -----------------------
:: -- An older "radix" environment (e.g. Python 3.11) would be ------
:: -- reused silently and fail later with confusing pip errors. -----
set ENV_PY=
for /f "delims=" %%v in ('call "%CONDA_EXE%" run -n %ENV_NAME% python -c "import platform; print(platform.python_version())"') do set ENV_PY=%%v
if "%ENV_PY%"=="" set ENV_PY=unknown
set ENV_PY_MAJOR=
set ENV_PY_MINOR=
for /f "tokens=1,2 delims=." %%a in ("%ENV_PY%") do (
    set ENV_PY_MAJOR=%%a
    set ENV_PY_MINOR=%%b
)
if not "%ENV_PY_MAJOR%.%ENV_PY_MINOR%"=="%REQUIRED_PY%" goto :wrong_python
echo  Python %ENV_PY% - OK.

:: -- Install PyTorch: CUDA build if an NVIDIA GPU is present, -----
:: -- CPU build otherwise. Both pinned to the exact versions this --
:: -- was tested against, so torchvision/timm/transformers etc. ----
:: -- (installed afterward) resolve against a known-compatible -----
:: -- torch build instead of whatever is newest that day. ----------
:: -- Installed before requirements.txt so everything pinned -------
:: -- there resolves against this exact torch build. ----------------
set TORCH_VERSION=2.14.1
set TORCHVISION_VERSION=0.29.1
set TORCHAUDIO_VERSION=2.11.0
where nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo  No NVIDIA GPU detected - installing CPU-only PyTorch.
    call "%CONDA_EXE%" run -n %ENV_NAME% pip install torch==%TORCH_VERSION% torchvision==%TORCHVISION_VERSION% torchaudio==%TORCHAUDIO_VERSION%
    if errorlevel 1 goto :error
) else (
    echo  NVIDIA GPU detected - installing CUDA-enabled PyTorch.
    call "%CONDA_EXE%" run -n %ENV_NAME% pip install torch==%TORCH_VERSION% torchvision==%TORCHVISION_VERSION% torchaudio==%TORCHAUDIO_VERSION% --index-url https://download.pytorch.org/whl/cu126
    if errorlevel 1 (
        echo  CUDA PyTorch install failed - falling back to CPU-only PyTorch.
        call "%CONDA_EXE%" run -n %ENV_NAME% pip install torch==%TORCH_VERSION% torchvision==%TORCHVISION_VERSION% torchaudio==%TORCHAUDIO_VERSION%
        if errorlevel 1 goto :error
    )
)

:: -- Install remaining dependencies --------------------------------
call "%CONDA_EXE%" run -n %ENV_NAME% pip install -r "%REPO_DIR%requirements.txt"
if errorlevel 1 goto :error

echo.
echo  ============================================================
echo   Installation complete!
echo   Double-click start_RADIX.bat (or the desktop shortcut)
echo   to launch the application.
echo  ============================================================
echo.
pause
exit /b 0

:error
echo.
echo  ERROR: Installation failed. Check the output above.
pause
exit /b 1

:wrong_python
echo.
echo  ERROR: Wrong Python version in the "%ENV_NAME%" environment.
echo     Found:     Python %ENV_PY%
echo     Accepted:  Python %REQUIRED_PY%.x  (tested with %PYTHON_VERSION%)
echo.
echo  To fix, open Anaconda Prompt and run:
echo     conda env remove -n %ENV_NAME% -y
echo  then run install.bat again. It will create a new "%ENV_NAME%"
echo  environment with the correct Python version.
echo.
echo  Note: other RADIX copies on this computer that use the
echo  "%ENV_NAME%" environment will use the new one as well.
pause
exit /b 1
