import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    CHANNEL_NAMES_FILE,
    default_data_dir,
    default_model_dir,
    get_user_channel_aliases,
    load_channel_aliases_file,
    set_channel_aliases,
)
from src.czi_convert import (
    convert_all,
    find_czi_files,
    is_converted,
    plan_sample,
)
from src.intensity_quant import (
    BARRIER_TISSUES,
    compute_threshold_percentile_suggestions,
    measure_barrier_intensity_batch,
    measure_root_morphometrics,
    normalize_channel,
    normalize_percentile_rgb,
)
from src.io_utils import (
    get_missing_channels,
    infer_species,
    is_segmentable,
    load_sample,
    missing_channels,
)
from src.plotting_utils import (
    crop_to_mask,
    to_uint8,
)
from src.ui_widgets import range_slider_with_boxes

# -------------------------
# CONSTANTS
# -------------------------
CHANNELS = ["TRITC", "FITC", "DAPI"]
CH_IDX = {"TRITC": 0, "FITC": 1, "DAPI": 2}
OVERLAY_CHANNELS = ["FITC", "TRITC"]
OVERLAY_COLORS = {"FITC": [0, 255, 0], "TRITC": [255, 0, 0]}
LINE_COLORS = {"FITC": "#2ca02c", "TRITC": "#d62728"}
TISSUES = ["Epidermis", "Exodermis", "Endodermis", "Cortex", "Vascular"]

THRESHOLD_GUIDE_PATH = Path(__file__).resolve().parent / "docs" / "THRESHOLDING.md"
try:
    # Drop the file's top-level title; the expander label already says it
    THRESHOLD_GUIDE = THRESHOLD_GUIDE_PATH.read_text(encoding="utf-8").partition("\n")[2]
except OSError:
    THRESHOLD_GUIDE = "Threshold guide not found (docs/THRESHOLDING.md)."

RAW = "Raw intensity"
NORM = "Normalized intensity"

# Always use prediction masks in the lab version
MASK_SOURCE = "Prediction (.npy)"


# -------------------------
# PAGE + SIDEBAR (one-time setup)
# -------------------------
st.set_page_config(layout="wide")

st.sidebar.subheader("Setup (folders)")
data_dir_input = st.sidebar.text_input(
    "Image folder",
    default_data_dir(),
    key="data_dir",
    help=(
        "Folder with one subfolder per sample; each subfolder holds that "
        "sample's TRITC, FITC and DAPI TIFFs. Default: the folder chosen "
        "at install (or 'data' next to this app). Copy your images there or "
        "paste a full path (e.g. C:\\Users\\you\\experiment\\data)."
    ),
)

model_dir_input = st.sidebar.text_input(
    "Model checkpoint file or folder",
    default_model_dir(),
    key="model_dir",
    help=(
        "Trained RADIX model used for segmentation. Default: the bundled "
        "'model' folder next to this app. Leave as is unless you were "
        "given a different checkpoint (.ckpt) to try."
    ),
)

pred_dir_override = st.sidebar.text_input(
    "Prediction folder (leave blank for auto)",
    "",
    key="pred_dir_override",
    help=(
        "Where segmentation masks (.npy) are written and read. Blank = "
        "'ml/predictions' next to your image folder (shown below). Only set "
        "this to reuse predictions saved somewhere else."
    ),
)

DATA_DIR = Path(data_dir_input)
EXP_DIR = DATA_DIR.parent
ML_DIR = EXP_DIR / "ml"
PRED_DIR = ML_DIR / "predictions"
MODEL_DIR = Path(model_dir_input)

if pred_dir_override.strip():
    PRED_DIR = Path(pred_dir_override.strip())

if not data_dir_input.strip() or not model_dir_input.strip():
    st.info("Please enter a data folder and model checkpoint/folder to begin.")
    st.stop()

st.sidebar.caption(f"Prediction folder: `{PRED_DIR}`")
_file_aliases = load_channel_aliases_file(DATA_DIR) if DATA_DIR.exists() else {}
with st.sidebar.expander("Channel file names", expanded=False):
    st.caption(
        "If your TIFFs aren't named DAPI/FITC/TRITC, add the keyword used in "
        "the filename (e.g. `cell_wall` for DAPI). Comma-separate several. "
        "Built-in names (DAPI/CW, FITC/GFP, TRITC/RFP) still work. "
        f"You can also save these in a `{CHANNEL_NAMES_FILE}` next to your images."
    )
    _ui_aliases = {}
    for _ch in ("DAPI", "FITC", "TRITC"):
        _ui_aliases[_ch] = st.text_input(
            f"{_ch} filename keyword(s)",
            ", ".join(_file_aliases.get(_ch, [])),
            key=f"alias_{_ch}_{DATA_DIR}",
            placeholder="e.g. cell_wall" if _ch == "DAPI" else "",
            help=(
                f"Text that identifies the {_ch} TIFF in each sample folder, "
                "matched against the filename. Leave blank if your files already "
                "use the built-in names. Separate several keywords with commas."
            ),
        )
set_channel_aliases(_ui_aliases)
ALIAS_KEY = tuple(sorted((k, tuple(v)) for k, v in get_user_channel_aliases().items()))

st.title("RADIX")

samples = sorted(p.stem for p in PRED_DIR.glob("*.npy")) if PRED_DIR.exists() else []


# -------------------------
# HELPERS
# -------------------------
@st.cache_resource(show_spinner=False, max_entries=12)
def load_sample_cached(sample_name, data_dir, pred_dir, alias_key=()):
    """Cached so moving a threshold slider doesn't re-read TIFFs from disk.

    alias_key only participates in the cache key, so changing the channel
    filename keywords re-reads the TIFFs.
    """
    return load_sample(sample_name, Path(data_dir), Path(pred_dir), CHANNELS)


@st.cache_data(show_spinner=False)
def scan_image_folders(data_dir, alias_key=()):
    """Which sample folders can be segmented (same rules as predict.py).

    Returns (ready, zero_filled, incomplete): ``ready`` has every channel,
    ``zero_filled`` is [(name, missing)] for folders missing few enough channels
    to run with zeros in their place, ``incomplete`` is [(name, missing)] for
    folders that can't be segmented.

    alias_key only participates in the cache key (see load_sample_cached).
    """
    ready, zero_filled, incomplete = [], [], []
    root = Path(data_dir)
    if not root.is_dir():
        return ready, zero_filled, incomplete
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        tifs = [p for ext in ("*.tif", "*.tiff") for p in sub.glob(ext)]
        missing = missing_channels(tifs, CHANNELS)
        if not missing:
            ready.append(sub.name)
        elif is_segmentable(tifs, CHANNELS):
            zero_filled.append((sub.name, missing))
        else:
            incomplete.append((sub.name, missing))
    return ready, zero_filled, incomplete


def _mode_suffix(mode):
    return "raw" if mode == RAW else "norm"


def _key(tissue, ch, mode):
    return f"{tissue.lower()}_{ch.lower()}_{_mode_suffix(mode)}"


def _default_range(mode):
    return (600, 65535) if mode == RAW else (15, 100)


def _bounds(mode):
    return (0, 65535) if mode == RAW else (0, 100)


def _thr_store():
    """Persistent threshold values (slider widgets only exist for the visible tissue)."""
    return st.session_state.setdefault("thr_store", {})


def _set_threshold(tissue, ch, mode, lo, hi):
    k = _key(tissue, ch, mode)
    _thr_store()[k] = (lo, hi)
    # Drop widget state so the slider re-seeds from the store on next render
    for suffix in ("_range", "_min", "_max"):
        st.session_state.pop(k + suffix, None)


def threshold_slider(tissue, ch, mode):
    k = _key(tissue, ch, mode)
    lo, hi = _thr_store().get(k, _default_range(mode))
    if f"{k}_range" not in st.session_state:
        st.session_state[f"{k}_range"] = (lo, hi)
        st.session_state[f"{k}_min"] = lo
        st.session_state[f"{k}_max"] = hi

    mn, mx = _bounds(mode)
    if mode == RAW:
        label, step = f"{ch} raw threshold", 10
    else:
        label, step = f"{ch} normalized threshold (%)", 1

    tip = (
        f"Pixels in this tissue whose {ch} intensity falls inside the range are "
        "counted as positive (highlighted in the preview). Drag the slider or type "
        "exact Min / Max values in the boxes beside it. "
        + (
            "Values are raw 16-bit intensities (0–65535)."
            if mode == RAW
            else "Values are percentages of the normalized (0–100%) intensity."
        )
    )
    lo, hi = range_slider_with_boxes(
        label, mn, mx, _default_range(mode), step=step, key=k, help=tip
    )
    _thr_store()[k] = (lo, hi)
    return lo, hi


def build_threshold_dict(mode):
    """{(tissue, channel): (lo, hi)} in the units the measurement code expects."""
    out = {}
    for tissue in BARRIER_TISSUES:
        for ch in OVERLAY_CHANNELS:
            lo, hi = _thr_store().get(_key(tissue, ch, mode), _default_range(mode))
            if mode == NORM:
                lo, hi = lo / 100, hi / 100
            out[(tissue, ch)] = (lo, hi)
    return out


# --- slider-button callbacks (run before widgets are re-created) ---
def cb_reset(tissue, mode):
    for ch in OVERLAY_CHANNELS:
        _set_threshold(tissue, ch, mode, *_default_range(mode))


def cb_copy_to_all(tissue, mode):
    for ch in OVERLAY_CHANNELS:
        lo, hi = _thr_store().get(_key(tissue, ch, mode), _default_range(mode))
        for t in BARRIER_TISSUES:
            _set_threshold(t, ch, mode, lo, hi)


def cb_apply_suggestion(pcol, scope, tissue):
    df = st.session_state.get("threshold_suggestions_df")
    if df is None or df.empty:
        return
    for _, row in df.iterrows():
        if scope == "tissue" and row["Tissue"] != tissue:
            continue
        lo = int(round(float(row[pcol]) / 10.0) * 10)
        lo = max(0, min(lo, 65535))
        _set_threshold(row["Tissue"], row["Channel"], RAW, lo, 65535)


def cb_step_sample(delta):
    cur = st.session_state.get("sample_selectbox")
    if cur in samples:
        i = samples.index(cur) + delta
        st.session_state["sample_selectbox"] = samples[max(0, min(i, len(samples) - 1))]


def tissue_mask(bio7, tissue):
    mask = bio7[tissue] > 0
    if tissue == "Cortex":
        mask = mask & ~(bio7["Aerenchyma"] > 0)
    return mask


def compute_views(raw, bio7, region, mode, thr, auto_crop):
    """Build preview images + threshold masks for one sample/tissue."""
    mask = tissue_mask(bio7, region)
    default = (0, 65535) if mode == RAW else (0.0, 1.0)

    rgb = to_uint8(normalize_percentile_rgb(raw))
    overlays, thr_only, ch_vals, pct = {}, {}, {}, {}

    for ch in OVERLAY_CHANNELS:
        img = raw[..., CH_IDX[ch]].astype(np.float32)
        vals = img if mode == RAW else normalize_channel(img)
        lo, hi = thr.get((region, ch), default)

        wall = mask & (vals >= lo) & (vals <= hi)
        ch_vals[ch] = vals[mask]
        n_mask = int(mask.sum())
        pct[ch] = (100.0 * int(wall.sum()) / n_mask) if n_mask else 0.0

        ov = rgb.copy()
        ov[wall] = OVERLAY_COLORS[ch]
        overlays[ch] = ov

        t = np.zeros_like(rgb)
        t[wall] = [255, 255, 255]
        thr_only[ch] = t

    if auto_crop and mask.any():
        _, (y0, y1, x0, x1) = crop_to_mask(rgb, mask)
        rgb = rgb[y0:y1, x0:x1]
        overlays = {c: v[y0:y1, x0:x1] for c, v in overlays.items()}
        thr_only = {c: v[y0:y1, x0:x1] for c, v in thr_only.items()}

    return {
        "rgb": rgb,
        "overlays": overlays,
        "thr_only": thr_only,
        "ch_vals": ch_vals,
        "pct": pct,
    }


def tissue_pct(raw, bio7, region, mode, thr, channels):
    """{channel: % of the tissue inside its threshold range}, without building images.

    Same number compute_views() reports as ``pct``, but cheap enough to run on
    every sample for the outlier check.
    """
    mask = tissue_mask(bio7, region)
    n_mask = int(mask.sum())
    default = (0, 65535) if mode == RAW else (0.0, 1.0)
    out = {}
    for ch in channels:
        img = raw[..., CH_IDX[ch]].astype(np.float32)
        vals = img if mode == RAW else normalize_channel(img)
        lo, hi = thr.get((region, ch), default)
        inside = mask & (vals >= lo) & (vals <= hi)
        out[ch] = (100.0 * int(inside.sum()) / n_mask) if n_mask else 0.0
    return out


def scan_tissue_pct(names, region, mode, thr, on_progress=None):
    """Threshold-positive % for every sample, for the outlier check.

    Returns (pcts, skipped, no_channel): ``pcts[ch][sample]`` is the % for each
    sample usable for that channel, ``skipped`` is {sample: reason} for samples
    left out of every channel, and ``no_channel[ch]`` lists samples with no
    image for that channel (zero-filled, so they would read 0% and skew the
    average).

    Loads straight from disk rather than load_sample_cached so scanning the whole
    dataset doesn't evict the few samples the preview is using.
    """
    pcts = {ch: {} for ch in OVERLAY_CHANNELS}
    no_channel = {ch: [] for ch in OVERLAY_CHANNELS}
    skipped = {}
    for i, name in enumerate(names):
        try:
            raw, bio7 = load_sample(name, Path(DATA_DIR), Path(PRED_DIR), CHANNELS)
            if not tissue_mask(bio7, region).any():
                skipped[name] = f"no {region} in the segmentation"
            else:
                absent = get_missing_channels(name, DATA_DIR, CHANNELS)
                present = [c for c in OVERLAY_CHANNELS if c not in absent]
                for ch, p in tissue_pct(raw, bio7, region, mode, thr, present).items():
                    pcts[ch][name] = p
                for ch in absent:
                    if ch in no_channel:
                        no_channel[ch].append(name)
        except Exception as e:
            skipped[name] = f"could not load: {e}"
        if on_progress:
            on_progress((i + 1) / len(names))
    return pcts, skipped, no_channel


OUTLIER_BOTH = "Highest and lowest (absolute difference)"
OUTLIER_HIGH = "Highest only"
OUTLIER_LOW = "Lowest only"
MIN_OUTLIER_SAMPLES = 3


def rank_outliers(pct_by_sample, n, direction):
    """Top ``n`` samples by distance from the average.

    Returns (mean, std, rows); each row is (sample, pct, diff, z) where ``diff``
    is pct - mean in percentage points. "Highest only"/"Lowest only" drop
    samples on the other side of the average, so fewer than ``n`` rows can come
    back.
    """
    names = list(pct_by_sample)
    vals = np.array([pct_by_sample[s] for s in names], dtype=float)
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    diff = vals - mean
    score = {OUTLIER_BOTH: np.abs(diff), OUTLIER_HIGH: diff, OUTLIER_LOW: -diff}[direction]
    rows = []
    for i in np.argsort(-score, kind="stable"):
        if len(rows) >= n or score[i] <= 0:
            break
        z = float(diff[i] / std) if std > 0 else 0.0
        rows.append((names[i], float(vals[i]), float(diff[i]), z))
    return mean, std, rows


def density_figure(vals, mode, ch, region, lo, hi, sugg_row=None):
    """KDE of tissue intensities with the current threshold range marked."""
    import plotly.graph_objects as go
    from scipy.stats import gaussian_kde

    vals = vals[np.isfinite(vals)]
    log_x = mode == RAW
    if log_x:
        vals = vals[vals > 0]
    if vals.size < 2 or vals.min() == vals.max():
        return None
    if vals.size > 50000:
        vals = np.random.default_rng(0).choice(vals, 50000, replace=False)

    try:
        kde = gaussian_kde(vals)
    except Exception:
        return None
    x_vals = np.linspace(vals.min(), vals.max(), 400)
    y_vals = kde(x_vals)

    is_dark = st.get_option("theme.base") == "dark"
    template = "plotly_dark" if is_dark else "plotly_white"
    ref_color = "rgba(255,255,255,0.6)" if is_dark else "rgba(0,0,0,0.6)"
    color = LINE_COLORS[ch]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_vals, y=y_vals, mode="lines", fill="tozeroy", name="Density", line=dict(color=color)
        )
    )

    def _vline(x, label, line_color, width, dash=None, y_label=1.0, size=11, angle=0):
        # Draw as a shape + separate annotation. add_vline(annotation_text=...)
        # is avoided: on a log axis Plotly puts annotations in log10 units but
        # shapes in data units, so labels land at 10^x and blow up the axis range.
        if not np.isfinite(x) or (log_x and x <= 0):
            return
        fig.add_shape(
            type="line",
            x0=x,
            x1=x,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color=line_color, width=width, dash=dash),
        )
        fig.add_annotation(
            x=np.log10(x) if log_x else x,
            y=y_label,
            yref="paper",
            text=label,
            showarrow=False,
            yanchor="bottom" if angle == 0 else "top",
            font=dict(size=size, color=line_color),
            textangle=angle,
        )

    if sugg_row is not None:
        for col in sugg_row.index:
            if col.startswith("p") and col[1:].isdigit():
                try:
                    _vline(
                        float(sugg_row[col]),
                        col,
                        ref_color,
                        1,
                        dash="dot",
                        y_label=0.98,
                        size=9,
                        angle=-90,
                    )
                except Exception:
                    pass

    for x, label in ((lo, "min"), (hi, "max")):
        _vline(x, label, color, 2)

    # Keep the axis on the data, so far-away lines (e.g. max=65535) can't stretch it
    xr = (np.log10(vals.min()), np.log10(vals.max())) if log_x else (vals.min(), vals.max())
    pad = 0.05 * (xr[1] - xr[0])
    fig.update_xaxes(range=[xr[0] - pad, xr[1] + pad])

    fig.update_layout(
        template=template,
        title=dict(text=f"{ch} — {region}", font=dict(size=13)),
        xaxis_title="Raw intensity" if log_x else "Normalized intensity",
        xaxis_type="log" if log_x else "linear",
        yaxis_title="Density",
        height=260,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=False,
    )
    return fig


@st.fragment
def suggestions_panel(region, threshold_mode):
    """Percentile-suggestion controls.

    A fragment, so the slow all-samples scan only reruns this block — the
    preview and spot-check elsewhere on the page don't grey out while it runs.
    Anything that changes state used outside the fragment (the suggestions
    table feeding the density plots, the slider values) ends with a full-app
    rerun.
    """
    st.caption("Scans every sample to suggest raw-intensity thresholds per tissue/channel.")

    if st.button(
        "Compute suggestions from all images",
        help="Pools the raw FITC/TRITC pixel intensities of each tissue across all samples and lists percentiles (p50–p99). Use these as data-driven minimum thresholds. Takes a while on large datasets.",
    ):
        st.session_state.pop("sugg_msg", None)
        with st.spinner("Scanning all samples for intensity statistics..."):
            suggestions_df = compute_threshold_percentile_suggestions(
                samples,
                DATA_DIR,
                PRED_DIR,
                CHANNELS,
                mask_source=MASK_SOURCE,
                gt_mask_dir=None,
            )
        errors = suggestions_df.attrs.get("errors", [])

        if suggestions_df.empty:
            st.session_state["sugg_msg"] = (
                "error",
                f"No valid samples found. Make sure prediction .npy files exist in: {PRED_DIR}",
                errors,
            )
        else:
            if errors:
                st.session_state["sugg_msg"] = (
                    "warning",
                    f"{len(errors)} sample(s) failed to load and were skipped.",
                    errors,
                )
            st.session_state["threshold_suggestions_df"] = suggestions_df
            st.rerun()  # full-app rerun so the density plots pick up the new lines

    msg = st.session_state.get("sugg_msg")
    if msg:
        kind, text, errors = msg
        (st.error if kind == "error" else st.warning)(text)
        if errors:
            with st.expander(f"Show errors ({len(errors)})"):
                for e in errors[:20]:
                    st.caption(e)

    sugg_df = st.session_state.get("threshold_suggestions_df")
    if sugg_df is None or sugg_df.empty:
        return

    st.dataframe(sugg_df, hide_index=True)

    pcols = [c for c in sugg_df.columns if c.startswith("p") and c[1:].isdigit()]
    if threshold_mode != RAW:
        st.caption("Switch to *Raw intensity* mode to apply suggestions.")
    elif pcols:
        pcol = st.selectbox(
            "Use as minimum threshold",
            pcols,
            index=min(2, len(pcols) - 1),
            key="apply_pcol",
            help="Pixels brighter than this percentile count as positive. E.g. p90 marks the brightest 10% of that tissue's pixels. The maximum is set to 65535 (no upper cap).",
        )
        a1, a2 = st.columns(2)
        # Plain buttons + st.rerun (not on_click): the sliders live outside this
        # fragment, so they only refresh on a full rerun.
        with a1:
            if st.button(
                "Apply to this tissue",
                width="stretch",
                help="Use the chosen percentile as the minimum for FITC and TRITC in the selected tissue only.",
            ):
                cb_apply_suggestion(pcol, "tissue", region)
                st.rerun()
        with a2:
            if st.button(
                "Apply to all",
                width="stretch",
                help="Use the chosen percentile as the minimum for FITC and TRITC in every tissue, each with its own value from the table.",
            ):
                cb_apply_suggestion(pcol, "all", region)
                st.rerun()


# -------------------------
# TABS
# -------------------------
tab_files, tab_seg, tab_tune, tab_batch = st.tabs(
    ["0 · Get the right files", "1 · Segmentation", "2 · Threshold tuning", "3 · Batch & export"]
)


# =========================
# TAB 0: GET THE RIGHT FILES (.czi -> per-channel TIFFs)
# =========================
with tab_files:
    st.markdown("### Get the right files")
    st.caption(
        "RADIX reads one TIFF per channel. If your images are Zeiss `.czi` files, this "
        "finds them in the image folder (at its root or inside sample folders) and splits "
        "them into DAPI / FITC / TRITC TIFFs. Your `.czi` files are never modified. "
        "Pixel size and the original metadata are kept."
    )

    for _msg in st.session_state.pop("czi_flash", []):
        _kind, _text = _msg
        getattr(st, _kind)(_text)

    _czis = find_czi_files(DATA_DIR)
    if not _czis:
        st.info(
            f"No `.czi` files found in `{DATA_DIR}`. If your images are already TIFFs, skip to tab 1."
        )
    else:
        _rows = []
        for _c in _czis:
            _out, _name = plan_sample(_c, DATA_DIR, _czis)
            _rows.append(
                {
                    ".czi file": str(_c.relative_to(DATA_DIR)),
                    "Sample folder": _out.name,
                    "Status": "already converted" if is_converted(_out, _name) else "to convert",
                }
            )
        _todo = sum(r["Status"] == "to convert" for r in _rows)
        st.caption(f"{len(_czis)} `.czi` file(s) found, {_todo} still to convert.")
        st.dataframe(pd.DataFrame(_rows), hide_index=True, width="stretch")

        _zc, _oc = st.columns(2)
        with _zc:
            _z_mode = st.radio(
                "Z-stacks",
                ["max", "keep"],
                format_func=lambda m: (
                    "Max projection (recommended)" if m == "max" else "Keep every plane (3D)"
                ),
                key="czi_z_mode",
                help="The model works on flat 2D images, so z-stacks are flattened by default.",
            )
        with _oc:
            _overwrite = st.checkbox(
                "Redo files that are already converted",
                value=False,
                key="czi_overwrite",
            )
        st.caption(
            "Channels are identified with the DAPI / FITC / TRITC names (including any you "
            'added under "Channel file names" in the sidebar), then by emission wavelength.'
        )

        if st.button("Convert .czi files", type="primary", disabled=not (_todo or _overwrite)):
            _bar = st.progress(0.0, text="Starting...")

            def _progress(done, total, czi):
                _bar.progress(
                    done / max(total, 1),
                    text=f"Converting {czi.name}..." if czi else "Done",
                )

            _results = convert_all(DATA_DIR, _z_mode, _overwrite, _progress)
            _bar.empty()

            _msgs = []
            _ok = [r for r in _results if r.outputs]
            if _ok:
                _msgs.append(
                    (
                        "success",
                        f"Converted {len(_ok)} file(s) into "
                        f"{sum(len(r.outputs) for r in _ok)} channel TIFF(s).",
                    )
                )
            for _r in _results:
                if _r.error:
                    _msgs.append(("error", f"`{_r.czi.name}` failed: {_r.error}"))
                for _w in _r.warnings:
                    _msgs.append(("warning", f"`{_r.czi.name}`: {_w}"))
            st.session_state["czi_flash"] = _msgs
            scan_image_folders.clear()
            st.rerun()


# =========================
# TAB 1: SEGMENTATION
# =========================
with tab_seg:
    st.markdown("### Run segmentation model")
    st.caption(
        "Runs predict.py on raw per-sample folders and saves full-size predictions "
        "for downstream RootLensX analysis."
    )

    flash = st.session_state.pop("seg_flash", None)
    if flash:
        st.success(flash)

    _ready, _zero_filled, _incomplete = scan_image_folders(str(DATA_DIR), ALIAS_KEY)
    st.caption(
        f"{len(_ready)} image folder(s) in `{DATA_DIR}` have all 3 channels "
        f"(using the channel file names in the sidebar)."
    )
    if _zero_filled:
        with st.expander(
            f"{len(_zero_filled)} folder(s) missing one channel (will be zero-filled)"
        ):
            st.caption(
                "The model was trained with single-channel dropout, so these are still "
                "segmented. Intensity measurements for the missing channel are left blank (NaN)."
            )
            for _name, _missing in _zero_filled:
                st.write(f"`{_name}` — no file found for {', '.join(_missing)}")
    if _incomplete:
        with st.expander(f"{len(_incomplete)} folder(s) skipped (too many channels missing)"):
            for _name, _missing in _incomplete:
                st.write(f"`{_name}` — no file found for {', '.join(_missing)}")

    if samples:
        st.caption(f"{len(samples)} prediction file(s) already found in `{PRED_DIR}`.")
    else:
        st.warning("No predictions found yet — run segmentation to get started.")

    seg_input_dir = str(DATA_DIR)
    seg_model_dir = str(MODEL_DIR)
    seg_output_dir = str(ML_DIR)
    seg_pred_dir = str(PRED_DIR)

    st.caption(f"Raw image input: `{seg_input_dir}`")
    st.caption(f"Model checkpoint/folder: `{seg_model_dir}`")
    st.caption(f"Segmentation output: `{seg_output_dir}`")
    st.caption(f"Prediction masks: `{seg_pred_dir}`")

    seg_save_vis = st.checkbox(
        "Save segmentation preview PNGs",
        value=False,
        key="seg_save_vis",
        help=(
            "Also save a colour-coded PNG of the predicted tissues for each sample "
            "(in the 'vis' folder under the segmentation output). Useful for "
            "checking segmentation quality; slows the run slightly."
        ),
    )

    run_segmentation = st.button(
        "Run segmentation",
        type="primary",
        help=(
            "Run the RADIX model on every sample in the image folder and save one "
            "tissue mask (.npy) per sample to the prediction folder. Existing "
            "predictions are overwritten. Needed once before threshold tuning "
            "and batch export."
        ),
    )

    if run_segmentation:
        if not Path(seg_input_dir).exists():
            st.error(f"Input folder does not exist: {seg_input_dir}")
        elif not Path(seg_model_dir).exists():
            st.error(f"Model checkpoint/folder does not exist: {seg_model_dir}")
        else:
            cmd = [
                sys.executable,
                "-u",
                "predict.py",
                "--data-dir",
                seg_input_dir,
                "--model-dir",
                seg_model_dir,
                "--output-dir",
                seg_output_dir,
            ]

            if not seg_save_vis:
                cmd.append("--no-vis")

            # predict.py runs in its own process, so hand it the channel keywords
            for _ch, _names in get_user_channel_aliases().items():
                cmd += [f"--{_ch.lower()}-name", ",".join(_names)]

            with st.expander("Show command", expanded=False):
                st.code(" ".join(cmd))

            progress_bar = st.progress(0)
            progress_text = st.empty()
            log_box = st.empty()

            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            total = None
            done = 0
            logs = []
            current_sample = ""

            assert process.stdout is not None  # guaranteed by stdout=PIPE above
            for line in process.stdout:
                line = line.rstrip()
                logs.append(line)

                if line.startswith("Discovered "):
                    m = re.search(r"Discovered\s+(\d+)\s+samples", line)
                    if m:
                        total = int(m.group(1))
                        progress_text.write(f"Progress: 0 / {total} (0.0%)")

                elif line.startswith("-- "):
                    current_sample = line.replace("-- ", "").strip()
                    done += 1
                    if total:
                        pct = done / total * 100
                        progress_bar.progress(min(done / total, 1.0))
                        progress_text.write(f"Progress: {done} / {total} ({pct:.1f}%)")
                    else:
                        progress_text.write(f"Processed: {done}")

                log_box.info(
                    f"Current sample: {current_sample}" if current_sample else "Starting..."
                )

            return_code = process.wait()

            if return_code == 0:
                load_sample_cached.clear()  # predictions changed on disk
                st.session_state["seg_flash"] = (
                    f"Segmentation finished. Predictions saved to {seg_pred_dir}. "
                    "Continue to the Threshold tuning tab."
                )
                st.rerun()
            else:
                st.error("Segmentation failed.")
                st.code("\n".join(logs) if logs else "(no output captured)")


# =========================
# TAB 2: THRESHOLD TUNING
# =========================
threshold_mode = st.session_state.get("threshold_mode", RAW)

with tab_tune:
    with st.expander("📖 How to set thresholds", expanded=False):
        st.markdown(THRESHOLD_GUIDE)

    if not samples:
        st.info(
            f"No prediction files found in `{PRED_DIR}`. Run segmentation in the "
            "first tab, or check the prediction folder path in the sidebar."
        )
    else:
        if st.session_state.get("sample_selectbox") not in samples:
            st.session_state["sample_selectbox"] = samples[0]

        left, right = st.columns([1, 2.2], gap="large")

        # ---------- LEFT: all controls ----------
        with left:
            with st.container(border=True):
                st.markdown("##### Sample")
                c_prev, c_sel, c_next = st.columns([1, 5, 1])
                with c_prev:
                    st.button(
                        "◀",
                        key="prev_sample",
                        on_click=cb_step_sample,
                        args=(-1,),
                        width="stretch",
                        help="Previous sample in the list",
                    )
                with c_next:
                    st.button(
                        "▶",
                        key="next_sample",
                        on_click=cb_step_sample,
                        args=(1,),
                        width="stretch",
                        help="Next sample in the list",
                    )
                with c_sel:
                    sample = st.selectbox(
                        "Sample",
                        samples,
                        key="sample_selectbox",
                        label_visibility="collapsed",
                        help="Sample shown in the preview. Thresholds are shared across all samples, so check several before running the batch.",
                    )
                st.caption(f"Sample {samples.index(sample) + 1} / {len(samples)}")

            with st.container(border=True):
                st.markdown("##### Tissue & thresholds")
                region = st.radio(
                    "Tissue",
                    TISSUES,
                    key="region_select",
                    horizontal=True,
                    help="Tissue whose FITC/TRITC thresholds you are editing. Each tissue has its own thresholds, and only pixels inside this tissue's mask are highlighted.",
                )

                threshold_mode = st.radio(
                    "Threshold mode",
                    [RAW, NORM],
                    key="threshold_mode",
                    horizontal=True,
                    help=(
                        "Raw: thresholds on the original 16-bit values (0–65535), "
                        "comparable across samples. Normalized: each image is rescaled "
                        "to 0–100% (1st–99.5th percentile), which evens out brightness "
                        "differences between images. Either way, reported intensities "
                        "are measured on the raw data."
                    ),
                )

                for ch in OVERLAY_CHANNELS:
                    threshold_slider(region, ch, threshold_mode)

                b1, b2 = st.columns(2)
                with b1:
                    st.button(
                        "Reset tissue",
                        on_click=cb_reset,
                        args=(region, threshold_mode),
                        width="stretch",
                        help="Reset this tissue's FITC/TRITC ranges to the defaults (raw 600–65535, normalized 15–100%).",
                    )
                with b2:
                    st.button(
                        "Copy to all tissues",
                        on_click=cb_copy_to_all,
                        args=(region, threshold_mode),
                        width="stretch",
                        help="Copy this tissue's FITC/TRITC ranges to all other tissues, overwriting their current values.",
                    )

                st.caption(
                    "Thresholds for other tissues are kept when you switch tissue — "
                    "see the summary in the *Batch & export* tab."
                )

            with st.expander("Percentile suggestions"):
                suggestions_panel(region, threshold_mode)

            with st.container(border=True):
                st.markdown("##### Outlier check")
                st.caption(
                    "Finds the samples whose % of positive pixels is furthest from "
                    "the average across all samples (selected tissue, current thresholds)."
                )
                outlier_ch = st.selectbox(
                    "Channel",
                    OVERLAY_CHANNELS,
                    key="outlier_channel",
                    help="Which channel's overlay % to compare. FITC and TRITC are ranked separately.",
                )
                outlier_dir = st.selectbox(
                    "Show",
                    [OUTLIER_BOTH, OUTLIER_HIGH, OUTLIER_LOW],
                    key="outlier_direction",
                    help="Rank by distance from the average in either direction, or only samples above / below it.",
                )
                n_outliers = st.number_input(
                    "Number of outliers",
                    min_value=1,
                    max_value=max(1, len(samples)),
                    value=min(3, max(1, len(samples))),
                    step=1,
                    key="outlier_n",
                    help="How many of the most extreme samples to show.",
                )
                o1, o2 = st.columns(2)
                with o1:
                    find_outliers = st.button(
                        "Find outliers",
                        width="stretch",
                        help=(
                            "Measures the overlay % of every sample for this tissue with the "
                            "current thresholds (reads every sample, so it can take a while). "
                            "Channel, direction and number can be changed afterwards without re-running."
                        ),
                    )
                with o2:
                    if st.button(
                        "Clear outliers", width="stretch", help="Hide the outlier check results."
                    ):
                        st.session_state.pop("outlier_results", None)

            with st.container(border=True):
                st.markdown("##### Random spot-check")
                n_spot = st.number_input(
                    "Number of random samples",
                    min_value=1,
                    max_value=max(1, len(samples)),
                    value=min(4, max(1, len(samples))),
                    step=1,
                    help="How many random samples to show with the current thresholds, as a quick check that they work beyond the sample you tuned on.",
                )
                s1, s2 = st.columns(2)
                with s1:
                    if st.button(
                        "Draw samples",
                        width="stretch",
                        help="Draw a new random set of samples for the spot-check.",
                    ):
                        rng = np.random.default_rng()
                        st.session_state["spot_samples"] = rng.choice(
                            samples, size=min(int(n_spot), len(samples)), replace=False
                        ).tolist()
                        # Only one of spot-check / outlier check is shown at a time
                        st.session_state.pop("outlier_results", None)
                with s2:
                    if st.button("Clear", width="stretch", help="Hide the spot-check images."):
                        st.session_state.pop("spot_samples", None)

        thr = build_threshold_dict(threshold_mode)
        # What a scan's numbers depend on; used to tell when results went stale
        scan_key = (region, threshold_mode, thr[(region, "FITC")], thr[(region, "TRITC")])

        if find_outliers:
            bar = st.progress(0.0, text="Measuring every sample…")
            pcts, skipped, no_channel = scan_tissue_pct(
                samples, region, threshold_mode, thr, on_progress=bar.progress
            )
            bar.empty()
            st.session_state["outlier_results"] = {
                "key": scan_key,
                "pcts": pcts,
                "skipped": skipped,
                "no_channel": no_channel,
            }
            st.session_state.pop("spot_samples", None)

        # ---------- RIGHT: preview ----------
        with right:
            # View options: one row, one column per option, above the sample title
            v1, v2, v3 = st.columns(3)
            with v1:
                auto_crop = st.checkbox(
                    "Auto-crop to selected tissue",
                    value=True,
                    key="auto_crop_preview",
                    help="Zoom the preview to the selected tissue so thin layers like the endodermis are easier to judge.",
                )
            with v2:
                show_masks = st.checkbox(
                    "Show threshold-only masks",
                    value=True,
                    key="show_threshold_only",
                    help="Also show positive pixels in white on black, without the image underneath, so it's easier to see exactly what passes the threshold.",
                )
            with v3:
                show_hist = st.checkbox(
                    "Show intensity distributions",
                    value=False,
                    key="show_intensity_hist",
                    help="Plot the distribution of pixel intensities in this tissue for each channel, with your threshold range marked (and percentile suggestions, if computed).",
                )

            try:
                raw, bio7 = load_sample_cached(sample, str(DATA_DIR), str(PRED_DIR), ALIAS_KEY)
                views = compute_views(raw, bio7, region, threshold_mode, thr, auto_crop)
                absent = get_missing_channels(sample, DATA_DIR, CHANNELS)
            except Exception as e:
                st.error(f"Could not load {sample}: {e}")
                views = None

            if views is not None:
                st.subheader(f"{sample} — {region}")
                if absent:
                    st.info(f"No {', '.join(absent)} file for this sample (zero-filled).")
                col_raw, col_fitc, col_tritc = st.columns(3)
                ch_cols = {"FITC": col_fitc, "TRITC": col_tritc}

                with col_raw:
                    st.image(views["rgb"], caption="Raw image", width="stretch")

                sugg_df = st.session_state.get("threshold_suggestions_df")

                for ch in OVERLAY_CHANNELS:
                    lo, hi = thr[(region, ch)]
                    if ch in absent:
                        with ch_cols[ch]:
                            st.caption(f"{ch}: no image for this sample")
                        continue
                    with ch_cols[ch]:
                        st.image(views["overlays"][ch], caption=f"{ch} overlay", width="stretch")
                        st.caption(f"{views['pct'][ch]:.1f}% of {region} pixels above threshold")

                        if show_masks:
                            st.image(
                                views["thr_only"][ch],
                                caption=f"{ch} threshold only",
                                width="stretch",
                            )

                        if show_hist:
                            sugg_row = None
                            if sugg_df is not None and not sugg_df.empty and threshold_mode == RAW:
                                match = sugg_df[
                                    (sugg_df["Tissue"] == region) & (sugg_df["Channel"] == ch)
                                ]
                                if len(match):
                                    sugg_row = match.iloc[0]

                            fig = density_figure(
                                views["ch_vals"][ch], threshold_mode, ch, region, lo, hi, sugg_row
                            )
                            if fig is None:
                                st.warning(f"No usable {ch} pixels for {region}.")
                            else:
                                st.plotly_chart(fig, width="stretch", key=f"hist_{ch}")

        # ---------- FULL WIDTH: spot-check ----------
        spot = [s for s in st.session_state.get("spot_samples", []) if s in samples]
        if spot:
            st.divider()
            st.subheader(f"Random spot-check ({region}, current thresholds)")
            spot_thr_only = st.toggle(
                "Show threshold only",
                key="spot_threshold_only",
                help="Switch the FITC/TRITC images from the overlay on the raw image to just the thresholded pixels (white on black).",
            )
            for name in spot:
                try:
                    raw_i, bio7_i = load_sample_cached(
                        name, str(DATA_DIR), str(PRED_DIR), ALIAS_KEY
                    )
                    v = compute_views(raw_i, bio7_i, region, threshold_mode, thr, auto_crop)
                    absent_i = get_missing_channels(name, DATA_DIR, CHANNELS)
                except Exception as e:
                    st.warning(f"{name}: {e}")
                    continue

                st.markdown(f"**{name}**")
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.image(v["rgb"], caption="Raw", width="stretch")
                for col, ch in ((c2, "FITC"), (c3, "TRITC")):
                    with col:
                        if ch in absent_i:
                            st.caption(f"{ch}: no image for this sample")
                        else:
                            st.image(
                                v["thr_only" if spot_thr_only else "overlays"][ch],
                                caption=(
                                    f"{ch} {'threshold only' if spot_thr_only else 'overlay'} "
                                    f"({v['pct'][ch]:.1f}%)"
                                ),
                                width="stretch",
                            )

        # ---------- FULL WIDTH: outlier check ----------
        res = st.session_state.get("outlier_results")
        if res and not spot:
            st.divider()
            st.subheader(f"Outlier check ({region}, {outlier_ch}, current thresholds)")
            if res["key"] != scan_key:
                st.warning(
                    "The tissue, threshold mode or thresholds changed since the outliers "
                    "were found. Click **Find outliers** again to update them."
                )
            else:
                pct_by_sample = {s: p for s, p in res["pcts"][outlier_ch].items() if s in samples}
                left_out = {s: why for s, why in res["skipped"].items()}
                left_out.update(
                    {s: f"no {outlier_ch} image" for s in res["no_channel"][outlier_ch]}
                )
                if len(pct_by_sample) < MIN_OUTLIER_SAMPLES:
                    st.info(
                        f"Need at least {MIN_OUTLIER_SAMPLES} samples with {region} and "
                        f"{outlier_ch} data to find outliers; found {len(pct_by_sample)}."
                    )
                else:
                    mean, std, rows = rank_outliers(pct_by_sample, int(n_outliers), outlier_dir)
                    st.caption(
                        f"Average {outlier_ch} overlay: **{mean:.1f}%** (SD {std:.1f}) across "
                        f"{len(pct_by_sample)} samples. Differences are in percentage points "
                        "from the average."
                    )
                    if not rows:
                        st.info("No samples differ from the average in that direction.")
                    else:
                        outlier_thr_only = st.toggle(
                            "Show threshold only",
                            key="outlier_threshold_only",
                            help="Switch the images from the overlay on the raw image to just the thresholded pixels (white on black).",
                        )
                        st.dataframe(
                            pd.DataFrame(
                                {
                                    "Sample": [r[0] for r in rows],
                                    f"{outlier_ch} overlay (%)": [round(r[1], 2) for r in rows],
                                    "Difference from average (pp)": [round(r[2], 2) for r in rows],
                                    "z-score": [round(r[3], 2) for r in rows],
                                }
                            ),
                            hide_index=True,
                            width="stretch",
                        )
                        for name, pct_val, diff, _z in rows:
                            try:
                                raw_i, bio7_i = load_sample_cached(
                                    name, str(DATA_DIR), str(PRED_DIR), ALIAS_KEY
                                )
                                v = compute_views(
                                    raw_i, bio7_i, region, threshold_mode, thr, auto_crop
                                )
                            except Exception as e:
                                st.warning(f"{name}: {e}")
                                continue
                            st.markdown(
                                f"**{name}** — {outlier_ch} {pct_val:.1f}% "
                                f"(**{diff:+.1f}** vs. average {mean:.1f}%)"
                            )
                            c1, c2 = st.columns(2)
                            with c1:
                                st.image(v["rgb"], caption="Raw", width="stretch")
                            with c2:
                                st.image(
                                    v["thr_only" if outlier_thr_only else "overlays"][outlier_ch],
                                    caption=(
                                        f"{outlier_ch} "
                                        f"{'threshold only' if outlier_thr_only else 'overlay'} "
                                        f"({pct_val:.1f}%)"
                                    ),
                                    width="stretch",
                                )
                if left_out:
                    with st.expander(f"{len(left_out)} sample(s) left out of the average"):
                        for s, why in sorted(left_out.items()):
                            st.markdown(f"- `{s}`: {why}")


# =========================
# TAB 3: BATCH & EXPORT
# =========================
with tab_batch:
    st.markdown("### Barrier intensity quantification")
    st.caption(
        "Measures epidermis/exodermis/cortex/endodermis/vascular TRITC and FITC. "
        "Positive-pixel masks are generated from either raw or normalized images "
        "(depending on threshold mode); intensities are always measured on raw data."
    )

    if not samples:
        st.info("No predictions yet — run segmentation first.")
    else:
        batch_thr = build_threshold_dict(threshold_mode)

        st.markdown(f"**Thresholds that will be used** — mode: *{threshold_mode}*")
        scale = 100 if threshold_mode == NORM else 1
        unit = " (%)" if threshold_mode == NORM else ""
        summary = pd.DataFrame(
            [
                {
                    "Tissue": t,
                    **{
                        f"{ch} min{unit}": round(batch_thr[(t, ch)][0] * scale)
                        for ch in OVERLAY_CHANNELS
                    },
                    **{
                        f"{ch} max{unit}": round(batch_thr[(t, ch)][1] * scale)
                        for ch in OVERLAY_CHANNELS
                    },
                }
                for t in TISSUES
            ]
        )
        st.dataframe(summary, hide_index=True)
        st.caption("Adjust these in the Threshold tuning tab (mode and ranges are shared).")

        include_thresholds_output = st.checkbox(
            "Include thresholds in output",
            value=True,
            key="include_thresholds_output",
            help=(
                "Add the threshold mode and each tissue's FITC/TRITC min/max as "
                "columns in the CSV, so you have a record of the settings that "
                "produced these numbers. Recommended."
            ),
        )

        run_barrier_batch = st.button(
            f"Run barrier intensity batch ({len(samples)} samples)",
            type="primary",
            help=(
                "Measure FITC/TRITC intensity in every tissue of every sample: "
                "<tissue>_<channel>_raw_mean (whole tissue, no threshold) and "
                "<tissue>_<channel>_thresholded_raw_mean (only pixels inside the "
                "threshold range), plus root and tissue areas (in pixels). "
                "Samples that fail are listed with an Error column."
            ),
        )

        if run_barrier_batch:
            batch_rows = []
            progress = st.progress(0, text="Running barrier intensity batch...")

            for i, sample_name in enumerate(samples):
                try:
                    raw_i, bio7_i = load_sample(sample_name, DATA_DIR, PRED_DIR, CHANNELS)

                    imputed_i = get_missing_channels(sample_name, DATA_DIR, CHANNELS)
                    rows = measure_barrier_intensity_batch(
                        raw_i,
                        bio7_i,
                        threshold_mode,
                        batch_thr,
                        imputed_channels=imputed_i,
                    )

                    rows["Sample"] = sample_name
                    rows["Imputed_channels"] = ";".join(imputed_i)
                    rows["Species"] = infer_species(sample_name)
                    rows["Mask_source"] = MASK_SOURCE
                    # Root geometry + tissue areas, incl. aerenchyma (pixel units)
                    rows.update(measure_root_morphometrics(bio7_i))

                    if include_thresholds_output:
                        rows["Threshold_mode"] = threshold_mode

                        for (tissue_name, channel_name), (low_thr, high_thr) in batch_thr.items():
                            prefix = f"{tissue_name}_{channel_name}"
                            rows[f"{prefix}_threshold_min"] = low_thr
                            rows[f"{prefix}_threshold_max"] = high_thr

                    batch_rows.append(rows)

                except Exception as e:
                    batch_rows.append(
                        {
                            "Sample": sample_name,
                            "Species": infer_species(sample_name),
                            "Error": str(e),
                        }
                    )

                progress.progress(
                    (i + 1) / len(samples),
                    text=f"Processed {i + 1} / {len(samples)}: {sample_name}",
                )

            progress.empty()
            st.session_state["barrier_batch_df"] = pd.DataFrame(batch_rows)

        if "barrier_batch_df" in st.session_state:
            result_df = st.session_state["barrier_batch_df"]
            st.markdown("#### Results")

            if "Error" in result_df.columns:
                n_err = int(result_df["Error"].notna().sum())
                if n_err:
                    st.warning(f"{n_err} sample(s) failed — see the Error column.")

            st.dataframe(result_df)

            st.download_button(
                "Download barrier intensity CSV",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="barrier_intensity_results.csv",
                mime="text/csv",
                help="Save the results table as a CSV (one row per sample) for analysis in Excel, R or Python.",
            )
