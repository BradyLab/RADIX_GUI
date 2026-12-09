"""Convert Zeiss .czi files into the per-channel TIFF layout RADIX reads.

    <data>/<sample>/<sample>_raw_CH(<DAPI|FITC|TRITC>)_CH<n>.ome.tif
    <data>/<sample>/<sample>_czi_metadata.xml        (the CZI's full metadata, untouched)

What is preserved
-----------------
* Pixel data and dtype (Z-stacks are max-projected unless ``z_mode="keep"``).
* Pixel size (X/Y/Z, micrometres) and the original channel name, written into each
  TIFF's OME-XML.
* The complete CZI metadata XML (objective, exposure, acquisition time, ...) as a
  sidecar file next to the TIFFs. The loaders only read ``*.tif*`` so it is ignored.

Channels are matched to DAPI/FITC/TRITC with the same keyword list the rest of the app
uses (config.get_channel_aliases, so the sidebar's "Channel file names" apply), then by
emission wavelength as a fallback. A channel that can't be identified is still written
(as ``CH(<its name>)``) and reported, never silently dropped or guessed.

The only code that touches the ``czifile`` package is ``_open_czi``; everything else is
plain numpy/tifffile so it can be tested without a real .czi.
"""

import os
import re
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile

from src.config import CHANNELS, get_channel_aliases

METADATA_SUFFIX = "_czi_metadata.xml"

# (low, high) emission wavelength in nm used only when no name/keyword matches.
_EMISSION_RANGES_NM = {"DAPI": (400, 490), "FITC": (490, 560), "TRITC": (560, 650)}

_SPATIAL = "YX"


@dataclass
class ChannelInfo:
    index: int
    name: str = ""
    short_name: str = ""
    fluor: str = ""
    dye: str = ""
    emission_nm: float | None = None

    @property
    def labels(self) -> list[str]:
        return [s for s in (self.name, self.short_name, self.fluor, self.dye) if s]

    @property
    def display(self) -> str:
        return self.name or self.short_name or self.fluor or self.dye or f"C{self.index + 1}"


@dataclass
class CziMetadata:
    channels: list[ChannelInfo]
    pixel_size_um: dict[str, float]  # keys among "X", "Y", "Z"
    xml: str


@dataclass
class ConversionResult:
    czi: Path
    outputs: list[Path] = field(default_factory=list)
    channel_map: list[tuple[str, str | None]] = field(default_factory=list)  # (czi name, RADIX)
    warnings: list[str] = field(default_factory=list)
    skipped: str | None = None  # reason, when nothing was written
    error: str | None = None


# ── Metadata ──────────────────────────────────────────────────────────────────


def _text(el, tag) -> str:
    child = el.find(tag)
    return (child.text or "").strip() if child is not None else ""


def parse_metadata(xml: str) -> CziMetadata:
    """Pull channel descriptions and pixel sizes out of the CZI XML (best effort)."""
    channels: list[ChannelInfo] = []
    sizes: dict[str, float] = {}
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return CziMetadata([], {}, xml)

    for i, ch in enumerate(root.findall(".//Information/Image/Dimensions/Channels/Channel")):
        try:
            em = float(_text(ch, "EmissionWavelength"))
        except ValueError:
            em = None
        channels.append(
            ChannelInfo(
                index=i,
                name=(ch.get("Name") or "").strip(),
                short_name=_text(ch, "ShortName"),
                fluor=_text(ch, "Fluor"),
                dye=_text(ch, "DyeName"),
                emission_nm=em,
            )
        )

    for d in root.findall(".//Scaling/Items/Distance"):
        axis = d.get("Id")
        try:
            meters = float(_text(d, "Value"))
        except ValueError:
            continue
        if axis in ("X", "Y", "Z") and meters > 0:
            sizes[axis] = meters * 1e6
    return CziMetadata(channels, sizes, xml)


# ── Channel identification ────────────────────────────────────────────────────


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _matches(alias: str, label: str) -> bool:
    """Whole-token match, or substring for aliases long enough not to be accidental."""
    a = _norm(alias)
    if not a:
        return False
    tokens = [_norm(t) for t in re.split(r"[^A-Za-z0-9]+", label) if t]
    if a in tokens:
        return True
    return len(a) >= 4 and a in _norm(label)


def identify_channels(infos: list[ChannelInfo], channels=CHANNELS) -> list[str | None]:
    """Map each CZI channel to one of ``channels`` (or None), each used at most once.

    Pass 1: the channel name / dye / fluor against the app's keyword list.
    Pass 2: emission wavelength, for whatever is still unmatched.
    """
    result: list[str | None] = [None] * len(infos)
    taken: set[str] = set()

    for ch in channels:
        aliases = get_channel_aliases(ch)
        for i, info in enumerate(infos):
            if result[i] is None and ch not in taken:
                if any(_matches(a, lab) for a in aliases for lab in info.labels):
                    result[i] = ch
                    taken.add(ch)

    for i, info in enumerate(infos):
        if result[i] is not None or info.emission_nm is None:
            continue
        for ch in channels:
            lo, hi = _EMISSION_RANGES_NM.get(ch, (0, 0))
            if ch not in taken and lo <= info.emission_nm < hi:
                result[i] = ch
                taken.add(ch)
                break
    return result


# ── Finding files / choosing output folders ───────────────────────────────────


def find_czi_files(data_dir) -> list[Path]:
    """Every .czi under ``data_dir`` (root or any subfolder), hidden folders skipped."""
    root = Path(data_dir)
    found: list[Path] = []
    if not root.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        found += [Path(dirpath) / f for f in sorted(filenames) if f.lower().endswith(".czi")]
    return found


def plan_sample(czi: Path, data_dir, all_czis) -> tuple[Path, str]:
    """(output folder, sample name) for ``czi``. Samples are always direct children of data_dir.

    * data/foo.czi            -> data/foo/
    * data/A/x.czi (only one .czi under A) -> data/A/  (sample name "A")
    * data/A/x.czi, data/A/y.czi           -> data/A_x/ and data/A_y/
    """
    root = Path(data_dir)
    rel = czi.relative_to(root)
    if len(rel.parts) == 1:
        return root / czi.stem, czi.stem
    top = rel.parts[0]
    siblings = [c for c in all_czis if c.relative_to(root).parts[:1] == (top,)]
    if len(siblings) == 1:
        return root / top, top
    name = "_".join([*rel.parts[:-1], czi.stem])
    return root / name, name


def is_converted(out_dir: Path, name: str) -> bool:
    return (out_dir / f"{name}{METADATA_SUFFIX}").is_file()


# ── Reading (the only czifile-dependent part) ─────────────────────────────────


@contextmanager
def _open_czi(path):
    """Yield (metadata_xml, scenes); scenes is [(dims, load)] with ``load() -> ndarray``."""
    try:
        import czifile
    except ImportError as exc:
        raise RuntimeError(
            "Reading .czi files needs the 'czifile' package: pip install czifile"
        ) from exc

    with czifile.CziFile(str(path)) as czi:
        xml = czi.metadata()
        scenes = czi.scenes
        items = scenes.items() if hasattr(scenes, "items") else enumerate(scenes)
        yield xml, [("".join(img.dims), img.asarray) for _, img in items]


# ── Conversion ────────────────────────────────────────────────────────────────


def _safe(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|()\s]+', "-", name).strip("-") or "unnamed"


def _split_axes(arr: np.ndarray, dims: str, z_mode: str):
    """Return (channels_first (C, [Z,] Y, X) array, axes str) with T/other axes validated."""
    for ax, n in zip(dims, arr.shape):
        if ax not in "CZYX" and n > 1:
            raise ValueError(
                f"unsupported axis '{ax}' of size {n} (dims={dims}); "
                "only channel, Z and XY data are supported"
            )
    # drop size-1 axes we don't handle, make sure C exists
    keep = [i for i, ax in enumerate(dims) if ax in "CZYX" or arr.shape[i] > 1]
    arr = arr.reshape([arr.shape[i] for i in keep])
    dims = "".join(dims[i] for i in keep)
    if "C" not in dims:
        arr, dims = arr[np.newaxis], "C" + dims
    order = [dims.index(a) for a in ("C", "Z", "Y", "X") if a in dims]
    arr = np.transpose(arr, order)
    dims = "".join(a for a in ("C", "Z", "Y", "X") if a in dims)
    if "Z" in dims and z_mode == "max":
        arr = arr.max(axis=dims.index("Z"))
        dims = dims.replace("Z", "")
    return arr, dims


def convert_czi(
    czi: Path,
    out_dir: Path,
    name: str,
    z_mode: str = "max",
    overwrite: bool = False,
    channels=CHANNELS,
) -> ConversionResult:
    """Convert one .czi into ``out_dir`` (see module docstring). Never raises for bad data."""
    czi, out_dir = Path(czi), Path(out_dir)
    res = ConversionResult(czi=czi)
    if z_mode not in ("max", "keep"):
        raise ValueError("z_mode must be 'max' or 'keep'")
    if is_converted(out_dir, name) and not overwrite:
        res.skipped = "already converted"
        return res

    try:
        with _open_czi(czi) as (xml, scenes):
            meta = parse_metadata(xml)
            if not scenes:
                res.error = "no image data found"
                return res
            multi = len(scenes) > 1
            for s, (dims, load) in enumerate(scenes, start=1):
                sc_name = f"{name}_S{s}" if multi else name
                sc_dir = out_dir.parent / sc_name if multi else out_dir
                if multi and is_converted(sc_dir, sc_name) and not overwrite:
                    res.warnings.append(f"scene {s}: already converted, skipped")
                    continue
                _write_scene(load(), dims, meta, sc_dir, sc_name, z_mode, channels, res)
    except Exception as exc:  # noqa: BLE001 - report per file, keep converting the rest
        res.error = f"{type(exc).__name__}: {exc}"
    return res


def _write_scene(arr, dims, meta, out_dir, name, z_mode, channels, res):
    data, axes = _split_axes(np.asarray(arr), dims, z_mode)
    n_ch = data.shape[0]
    infos = meta.channels if len(meta.channels) == n_ch else [ChannelInfo(i) for i in range(n_ch)]
    if meta.channels and len(meta.channels) != n_ch:
        res.warnings.append(
            f"metadata lists {len(meta.channels)} channel(s) but the image has {n_ch}; "
            "channel names could not be used"
        )
    assigned = identify_channels(infos, channels)

    out_dir.mkdir(parents=True, exist_ok=True)
    img_axes = axes[1:]
    ome = {"axes": img_axes}
    for ax in "XYZ":
        if ax in meta.pixel_size_um and ax in img_axes:
            ome[f"PhysicalSize{ax}"] = meta.pixel_size_um[ax]
            ome[f"PhysicalSize{ax}Unit"] = "µm"

    for c in range(n_ch):
        radix = assigned[c]
        info = infos[c]
        label = radix or _safe(info.display)
        res.channel_map.append((info.display, radix))
        if radix is None:
            res.warnings.append(
                f"{name}: channel '{info.display}' is not DAPI/FITC/TRITC "
                f"(saved as CH({label}); add its name under 'Channel file names' to map it)"
            )
        path = out_dir / f"{name}_raw_CH({label})_CH{c + 1}.ome.tif"
        tifffile.imwrite(path, data[c], metadata={**ome, "Channel": {"Name": info.display}})
        res.outputs.append(path)

    missing = [ch for ch in channels if ch not in assigned]
    if missing:
        res.warnings.append(f"{name}: no channel identified as {', '.join(missing)}")
    (out_dir / f"{name}{METADATA_SUFFIX}").write_text(meta.xml, encoding="utf-8")


def convert_all(data_dir, z_mode="max", overwrite=False, progress=None) -> list[ConversionResult]:
    """Convert every .czi under ``data_dir``. ``progress(done, total, czi)`` is optional."""
    czis = find_czi_files(data_dir)
    results = []
    for i, czi in enumerate(czis):
        if progress:
            progress(i, len(czis), czi)
        out_dir, name = plan_sample(czi, data_dir, czis)
        results.append(convert_czi(czi, out_dir, name, z_mode, overwrite))
    if progress:
        progress(len(czis), len(czis), None)
    return results
