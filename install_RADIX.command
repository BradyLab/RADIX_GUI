#!/bin/bash
# ============================================================
#  RADIX - one-time environment setup (macOS)
#  Double-click this file ONCE on a new Mac, then use
#  start_RADIX.command to launch the app.
#
#  Requires: Miniconda or Anaconda installed
#  Download Miniconda: https://docs.conda.io/en/latest/miniconda.html
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME=radix
PYTHON_VERSION=3.14.10
# Any 3.14.x is accepted in an existing environment (derived from PYTHON_VERSION).
REQUIRED_PY="${PYTHON_VERSION%.*}"
TORCH_VERSION=2.14.1
TORCHVISION_VERSION=0.29.1
TORCHAUDIO_VERSION=2.11.0

echo ""
echo " RADIX - Installing environment..."
echo " This will take a few minutes on first run."
echo ""

# -- Find conda --------------------------------------------------
CONDA_EXE=""
for candidate in \
    "$HOME/miniconda3/bin/conda" \
    "$HOME/anaconda3/bin/conda" \
    "/opt/miniconda3/bin/conda" \
    "/opt/anaconda3/bin/conda" \
    "/opt/homebrew/Caskroom/miniconda3/base/bin/conda" \
    "/opt/homebrew/anaconda3/bin/conda"
do
    if [ -x "$candidate" ]; then
        CONDA_EXE="$candidate"
        break
    fi
done

if [ -z "$CONDA_EXE" ]; then
    echo ""
    echo " ERROR: conda not found. Please install Miniconda first:"
    echo " https://docs.conda.io/en/latest/miniconda.html"
    echo ""
    read -p " Press Enter to close..."
    exit 1
fi

echo " Found conda: $CONDA_EXE"

# -- Accept Anaconda's Terms of Service for the default channels --
# -- Newer conda versions refuse to install anything from the -----
# -- defaults channels until this is accepted; without it, the ----
# -- next step fails with a ToS/certificate-looking error. Older ---
# -- conda versions don't have the "tos" command at all, so -------
# -- failures here are silently ignored (best-effort, non-fatal). --
"$CONDA_EXE" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1
"$CONDA_EXE" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r    >/dev/null 2>&1

# -- Create environment (skip if it already exists) ---------------
if "$CONDA_EXE" env list | grep -qE "^${ENV_NAME} "; then
    echo " Environment \"$ENV_NAME\" already exists - checking its Python version."
else
    # --override-channels -c conda-forge avoids Anaconda's defaults
    # channels entirely, so the ToS gate never comes up regardless of
    # whether the "tos accept" calls above worked on this conda version.
    "$CONDA_EXE" create -n "$ENV_NAME" --override-channels -c conda-forge python=$PYTHON_VERSION -y
    if [ $? -ne 0 ]; then
        echo ""
        echo " ERROR: Environment creation failed. Check the output above."
        read -p " Press Enter to close..."
        exit 1
    fi
fi

# -- Check the environment's Python version -----------------------
# -- An older "radix" environment (e.g. Python 3.11) would be ------
# -- reused silently and fail later with confusing pip errors. -----
ENV_PY=$("$CONDA_EXE" run -n "$ENV_NAME" python -c "import platform; print(platform.python_version())" 2>/dev/null | tail -n 1)
[ -z "$ENV_PY" ] && ENV_PY="unknown"
case "$ENV_PY" in
    "$REQUIRED_PY".*)
        echo " Python $ENV_PY - OK."
        ;;
    *)
        echo ""
        echo " ERROR: Wrong Python version in the \"$ENV_NAME\" environment."
        echo "    Found:     Python $ENV_PY"
        echo "    Accepted:  Python $REQUIRED_PY.x  (tested with $PYTHON_VERSION)"
        echo ""
        echo " To fix, open Terminal and run:"
        echo "    conda env remove -n $ENV_NAME -y"
        echo " then run install_RADIX.command again. It will create a new"
        echo " \"$ENV_NAME\" environment with the correct Python version."
        echo ""
        echo " Note: other RADIX copies on this computer that use the"
        echo " \"$ENV_NAME\" environment will use the new one as well."
        read -p " Press Enter to close..."
        exit 1
        ;;
esac

# -- Install PyTorch (CPU/MPS build — Apple Silicon uses MPS automatically) --
echo ""
echo " Installing PyTorch..."
"$CONDA_EXE" run -n "$ENV_NAME" pip install torch==$TORCH_VERSION torchvision==$TORCHVISION_VERSION torchaudio==$TORCHAUDIO_VERSION
if [ $? -ne 0 ]; then
    echo ""
    echo " ERROR: PyTorch install failed. Check the output above."
    read -p " Press Enter to close..."
    exit 1
fi

# -- Install remaining dependencies --------------------------------
echo ""
echo " Installing remaining packages..."
"$CONDA_EXE" run -n "$ENV_NAME" pip install -r "$SCRIPT_DIR/requirements.txt"
if [ $? -ne 0 ]; then
    echo ""
    echo " ERROR: Installation failed. Check the output above."
    read -p " Press Enter to close..."
    exit 1
fi

echo ""
echo " ============================================================"
echo "  Installation complete!"
echo "  Double-click start_RADIX.command to launch the application."
echo " ============================================================"
echo ""
read -p " Press Enter to close..."
