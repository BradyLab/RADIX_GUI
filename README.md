# RADIX — Setup & Usage Guide

## What this is

RADIX segments plant root cross-section microscopy images into 7 anatomical
regions (whole root, epidermis, exodermis, endodermis, vascular, aerenchyma,
background) using a trained deep learning model (DINOv2 + DPT decoder). You
give it your raw TIFF images, it runs the model, and gives you back:

- Per-sample prediction masks
- Overlay preview images
- A CSV of per-tissue fluorescence intensity measurements

No coding is required, and no internet connection is needed after setup.
Everything runs locally on your computer.

## Install (Windows)

1. Download **`RADIX_Setup_vX.Y.Z.exe`** from the
   [Releases page](https://github.com/BradyLab/RADIX_GUI/releases) (under
   *Assets*). You don't need git, Python or conda.

2. Double-click it. Windows may show **"Windows protected your PC"** because the
   installer isn't code-signed yet: click **More info → Run anyway**.

3. Follow the prompts. When asked, choose where RADIX should keep your images
   and results (the default is `Documents\RADIX\data`). You can change this
   later inside the app, and uninstalling never deletes it.

4. A setup window then downloads and installs the components (Python, PyTorch
   and the trained model, several GB). This takes **10-20 minutes** and needs an
   internet connection. Leave the window open until it says "RADIX is ready."

5. Open RADIX from the **RADIX** icon on your desktop (or the Start menu).

To remove RADIX: *Settings → Apps → RADIX → Uninstall*. Your images and results
are left in place.

### Install on Mac, or from source

These routes use conda and are also what you want if you are developing RADIX.

1. Install Miniconda: <https://docs.conda.io/en/latest/miniconda.html>
   Accept all defaults during installation. Restart your computer after.

2. Download this repository (green **Code** button → *Download ZIP*, then
   unzip) and run the installer for your operating system:

   - **Windows:** double-click `install.bat`
   - **Mac:** double-click `install_RADIX.command`

   Wait for it to finish (5-15 minutes — it downloads packages, including
   PyTorch). You will see "Installation complete!" when done.

   **Mac only:** if double-clicking does nothing, right-click the file →
   Open (you may need to do this once to bypass Gatekeeper), or run it
   from Terminal: `bash install_RADIX.command`

   Download the trained model (`.ckpt`) from the
   [v0.1 release](https://github.com/BradyLab/RADIX_GUI/releases/tag/v0.1)
   and put it in the `model` folder.

## Preparing your images

Put your images inside your RADIX data folder (the one you chose during
install, by default `Documents\RADIX\data`; when running from source, the `data`
folder next to this file). Each sample needs its own subfolder containing 3 TIFF files — one per fluorescence
channel:

```text
data\
  my_sample_01\
    my_sample_01_DAPI.tif
    my_sample_01_FITC.tif
    my_sample_01_TRITC.tif
  my_sample_02\
    my_sample_02_DAPI.tif
    ...
```

The channel is matched by filename (case-insensitive), and these
alternate names are also recognized:

| Channel | Recognized names         |
| ------- | ------------------------ |
| DAPI    | `DAPI`, `CW`, `CALCOFLUOR` |
| FITC    | `FITC`, `GFP`            |
| TRITC   | `TRITC`, `RFP`           |

**Have Zeiss `.czi` files instead?** Put them in the `data` folder (directly,
or inside a subfolder) and open the **0 · Get the right files** tab, then click
*Convert .czi files*. Each one is split into DAPI / FITC / TRITC TIFFs in its
own sample folder, with pixel size kept in the TIFFs and the full CZI metadata
saved next to them as `<sample>_czi_metadata.xml`. Your `.czi` files are not
changed. Z-stacks are flattened by max projection. The same conversion is
available from a terminal: `python czi_to_tiff.py data`.

A sample is skipped if all 3 channels aren't found — the app will tell you
which ones are missing. If your imaging setup produces a different channel
(e.g. brightfield) instead of one of the three above, contact Stefan before
running a full batch — the model expects exactly these three channel types
as input and a substitute channel may need to be mapped in first.

The trained model checkpoint is downloaded automatically during install, so
you do not need to provide one.

## Running RADIX

- **Windows (installed with the installer):** double-click the **RADIX** icon on
  your desktop. A small RADIX window appears and your browser opens to the app.
  **Close that window (or click *Quit RADIX*) when you are done** — that stops
  RADIX. Opening the icon again while it is running just reopens the browser.
- **Windows (from source):** double-click `start_RADIX.bat`
- **Mac:** double-click `start_RADIX.command`

If the browser doesn't open, go to <http://localhost:8501> in
Chrome/Firefox/Safari (the RADIX window's **Open RADIX** button also works).

In the app:

1. Confirm the "Image folder" (left sidebar) points to your data folder
   (this is the default — only change it if your images are elsewhere.
   You can copy the path ending in `./image` into the left sidebar).
2. Open the "Segmentation inference" panel and click "Run segmentation".
   This processes every sample in your data folder. Progress is shown
   live. A GPU (NVIDIA) will finish in seconds per image; without one,
   expect roughly 30-90 seconds per image on CPU.
   If predictions already exist and you moved them, you can copy the
   path to the predictions into the left sidebar under "Prediction folder".
3. Once finished, use the "Sample" dropdown to browse each image with its
   predicted tissue overlays (FITC/TRITC), and the "Barrier intensity
   quantification" panel to measure and export intensities per tissue.

### Setting thresholds

Before exporting, set the FITC/TRITC thresholds in the **Threshold tuning**
tab. In short: raise the minimum until the cell-wall pixels are separated
from the background, and stop there. A few background pixels left in are
fine. See [docs/THRESHOLDING.md](docs/THRESHOLDING.md) for the full guide
(also available in the app under "How to set thresholds").

## Where your results go

Everything is written next to your data folder, in a sibling `ml` folder
(by default `Documents\RADIX\ml`):

```text
ml\predictions\   <- one .npy mask file per sample
ml\vis\           <- overlay preview PNGs (if enabled)
ml\measurements.csv
```

You can copy this whole `ml` folder back to share results.

## Troubleshooting

**The installer's setup window reports a failure** (or you closed it early) —
check your internet connection, then run **Start menu → RADIX → Repair RADIX**.
It re-runs the download steps and skips anything already finished. A log is
saved at `%LOCALAPPDATA%\RADIX\install.log`; send it to Stefan if the repair
fails too.

**Windows says "Windows protected your PC"** — expected for an unsigned
installer. Click **More info → Run anyway**.

**RADIX won't start from the desktop icon** — the RADIX window shows the path
of a log file (`%LOCALAPPDATA%\RADIX\radix.log`); send that to Stefan.

**(Conda installs only) `install.bat` / `install_RADIX.command` crashes the first time you run it,
with an error mentioning "Terms of Service"** (or something about
certificates/channels) — this is a one-time Anaconda requirement on newer
conda installs, unrelated to RADIX itself. The installer already tries to
accept this automatically, but if it still fails, open a terminal
(Command Prompt on Windows, Terminal on Mac) and run:

```sh
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
```

Then re-run `install.bat` / `install_RADIX.command`. (If your conda is old
enough not to have the `tos` command at all, you don't need this step —
that error won't happen on older conda.)

**(Conda installs only) "conda not found"** — Miniconda isn't installed, or wasn't added to PATH.
Reinstall Miniconda and make sure to restart your computer afterward.

**"No prediction files found"** — you haven't run segmentation yet. Open the
"Segmentation inference" panel and click "Run segmentation".

**App is very slow** — normal on a computer without an NVIDIA GPU; each image
is a large deep-learning model pass. Let it run in the background; it will
finish.

**Anything else** — copy the error message shown in the black terminal window
(or the "Show command" / error box in the app) and send it to Stefan.

## Contact

Questions or unexpected results: Stefan Sanow
(ssanow@ucdavis.edu or stefansanow7@gmail.com or +1 (530) 761-3364)
