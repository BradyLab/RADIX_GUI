"""Launcher helpers and the install-time default folders."""

import json
import socket

from src import launcher
from src.config import DATA_DIR_ENV, MODEL_DIR_ENV, default_data_dir, default_model_dir


def test_defaults_without_env(monkeypatch):
    monkeypatch.delenv(DATA_DIR_ENV, raising=False)
    monkeypatch.delenv(MODEL_DIR_ENV, raising=False)
    assert default_data_dir() == "data"
    assert default_model_dir() == "model"


def test_defaults_from_env(monkeypatch):
    monkeypatch.setenv(DATA_DIR_ENV, r"D:\lab\images")
    monkeypatch.setenv(MODEL_DIR_ENV, "  ")  # blank is ignored
    assert default_data_dir() == r"D:\lab\images"
    assert default_model_dir() == "model"


def test_read_config_missing_or_bad(tmp_path):
    assert launcher.read_config(tmp_path / "nope.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert launcher.read_config(bad) == {}
    bad.write_text("[1, 2]")
    assert launcher.read_config(bad) == {}


def test_build_env_uses_config_and_ensure_creates_dir(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"data_dir": str(tmp_path / "my" / "data")}))
    env = launcher.build_env(launcher.read_config(cfg), base_env={})
    assert env[DATA_DIR_ENV] == str(tmp_path / "my" / "data")
    assert env[MODEL_DIR_ENV].endswith("model")
    assert launcher.ensure_data_dir(env).is_dir()


def test_build_env_falls_back_to_documents():
    env = launcher.build_env({}, base_env={})
    assert env[DATA_DIR_ENV].endswith("RADIX\\data") or env[DATA_DIR_ENV].endswith("RADIX/data")


def test_config_path_override(monkeypatch, tmp_path):
    monkeypatch.setenv(launcher.CONFIG_ENV, str(tmp_path / "c.json"))
    assert launcher.config_path() == tmp_path / "c.json"


def test_pick_port_skips_busy_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        busy = s.getsockname()[1]
        assert launcher.pick_port(busy) != busy
    assert launcher.pick_port(busy) == busy


def test_health_ok_false_when_nothing_listening():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert launcher.health_ok(port, timeout=0.2) is False


def test_read_config_accepts_ansi_and_bom(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_bytes(b"\xef\xbb\xbf" + json.dumps({"data_dir": "x"}).encode())
    assert launcher.read_config(cfg) == {"data_dir": "x"}
    cfg.write_bytes('{"data_dir": "C:\\\\Users\\\\Zo\u00eb\\\\data"}'.encode("cp1252"))
    assert launcher.read_config(cfg)["data_dir"].endswith("data")


def test_instance_lock_is_exclusive():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    first = launcher.acquire_instance_lock(port)
    assert first is not None
    assert launcher.acquire_instance_lock(port) is None
    first.close()
    again = launcher.acquire_instance_lock(port)
    assert again is not None
    again.close()
