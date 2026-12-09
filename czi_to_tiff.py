"""Split Zeiss .czi files into per-channel TIFFs in the layout RADIX expects.

    python czi_to_tiff.py data                    # every .czi under data/
    python czi_to_tiff.py data --z keep --overwrite

Same conversion as the app's "0 · Get the right files" tab (see src/czi_convert.py).
Needs:  pip install czifile
"""

import argparse
import sys
from pathlib import Path

from src.config import load_channel_aliases_file, set_channel_aliases
from src.czi_convert import convert_all, find_czi_files


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("data_dir", type=Path, help="Folder with .czi files (root or in subfolders)")
    p.add_argument("--z", choices=["max", "keep"], default="max", help="Z-stack handling")
    p.add_argument("--overwrite", action="store_true", help="Redo files already converted")
    for ch in ("dapi", "fitc", "tritc"):
        p.add_argument(
            f"--{ch}-name",
            default=None,
            help=f"Extra name(s) a CZI channel may have for {ch.upper()}, comma-separated.",
        )
    args = p.parse_args()

    data_dir = args.data_dir.resolve()
    aliases = load_channel_aliases_file(data_dir)
    for ch in ("DAPI", "FITC", "TRITC"):
        cli = getattr(args, f"{ch.lower()}_name")
        if cli:
            aliases[ch] = [s.strip() for s in cli.split(",") if s.strip()] + aliases.get(ch, [])
    set_channel_aliases(aliases)

    if not find_czi_files(data_dir):
        sys.exit(f"No .czi files found under {data_dir}")

    failed = 0
    for r in convert_all(data_dir, args.z, args.overwrite):
        if r.error:
            failed += 1
            print(f"FAILED  {r.czi.name}: {r.error}")
        elif r.skipped:
            print(f"skipped {r.czi.name} ({r.skipped})")
        else:
            print(f"ok      {r.czi.name} -> {len(r.outputs)} TIFF(s) in {r.outputs[0].parent}")
        for w in r.warnings:
            print(f"  warning: {w}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
