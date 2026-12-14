"""installer/runtime.json must agree with install.bat (the conda route) and be well-formed."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RT = json.loads((ROOT / "installer" / "runtime.json").read_text(encoding="utf-8"))
BAT = (ROOT / "install.bat").read_text(encoding="utf-8")


def _bat(name: str) -> str:
    m = re.search(rf"^set {name}=(\S+)", BAT, re.MULTILINE)
    assert m, f"{name} not found in install.bat"
    return m.group(1)


def test_pins_match_install_bat():
    assert RT["python"] == _bat("PYTHON_VERSION")
    assert RT["torch"] == _bat("TORCH_VERSION")
    assert RT["torchvision"] == _bat("TORCHVISION_VERSION")
    assert RT["torchaudio"] == _bat("TORCHAUDIO_VERSION")
    assert RT["cuda_index_url"] in BAT


def test_download_entries_are_well_formed():
    for key in ("uv", "model"):
        assert RT[key]["url"].startswith("https://")
        assert re.fullmatch(r"[0-9a-f]{64}", RT[key]["sha256"])
    assert RT["model"]["url"].endswith(RT["model"]["filename"])
    assert RT["model"]["filename"].endswith(".ckpt")
