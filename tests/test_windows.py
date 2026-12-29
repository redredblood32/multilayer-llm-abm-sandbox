"""Exercise Windows launch and storage contracts on either supported platform."""
import errno
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from shared_json_io import platform_io

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "launcher"))
sys.path.insert(0, str(ROOT / "tools"))
import common
import check_windows
import run_tests
import windows_setup


def test_windows_home_and_environments(monkeypatch, tmp_path):
    local = tmp_path / "Local apps"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(common, "WINDOWS", True)
    base = common.default_home()
    assert base == local / "LLM-ABM"
    for app in common.APPS:
        assert common.interpreter(base, app) == base / "environments" / app / "Scripts/python.exe"
        assert common.environment(base, base / "data", app)["PYTHONUTF8"] == "1"


def test_only_completed_build_can_replace_pointer(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "WINDOWS", True)
    assert common.active_build(tmp_path) is None
    old, new = tmp_path / "build-123", tmp_path / "build-a_bc"
    for folder in old, new:
        folder.mkdir()
    common.activate(tmp_path, old)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", Mock(side_effect=PermissionError))
        with pytest.raises(PermissionError):
            common.activate(tmp_path, new)
    assert common.active_build(tmp_path) == old
    assert set(tmp_path.iterdir()) == {old, new, tmp_path / "current.txt"}
    common.activate(tmp_path, new)
    assert common.active_build(tmp_path) == new


@pytest.mark.parametrize("name", ["../build-a", "build-a/data", "build-a&echo", "build-missing"])
def test_pointer_rejects_invalid_or_missing_build(tmp_path, monkeypatch, name):
    monkeypatch.setattr(common, "WINDOWS", True)
    (tmp_path / "current.txt").write_text(name)
    assert common.active_build(tmp_path) is None


def test_managed_interpreter_must_belong_to_installation(tmp_path, monkeypatch):
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", str(managed))
    monkeypatch.setenv("LLM_ABM_UV", "uv.exe")
    for folder in managed, tmp_path:
        python = folder / "python.exe"
        python.touch()
        lookup = Mock(return_value=f"{python}\r\n")
        monkeypatch.setattr(subprocess, "check_output", lookup)
        if folder == managed:
            assert windows_setup.python_executable("3.13") == python.resolve()
        else:
            with pytest.raises(ValueError):
                windows_setup.python_executable("3.13")
        assert "--offline" in lookup.call_args.args[0]


def test_windows_test_profile_is_disposable(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    env = run_tests.windows_test_environment(tmp_path)
    assert "OPENAI_API_KEY" not in env
    for key in ("APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "USERPROFILE"):
        assert Path(env[key]).is_relative_to(tmp_path) and Path(env[key]).is_dir()


def test_lock_is_exclusive_until_close(tmp_path):
    path = tmp_path / "launcher.lock"
    with path.open("a") as second:
        with path.open("a") as first:
            assert common.try_lock(first)
            assert not common.try_lock(second)
        assert common.try_lock(second)


def test_worker_lock_keeps_lease_readable(tmp_path):
    path = tmp_path / "lease.json"
    with path.open("w+b") as first, path.open("r+b") as second:
        platform_io.lock(first)
        first.write(b"{}")
        first.flush()
        assert second.read() == b"{}"
        with pytest.raises(BlockingIOError):
            platform_io.lock(second, wait=False)
        platform_io.unlock(first)
        platform_io.lock(second, wait=False)
        platform_io.unlock(second)
    assert path.read_bytes() == b"{}"


def test_windows_byte_lock_recovers_position(tmp_path, monkeypatch):
    positions = []
    def lock(fd, command, length):
        positions.append((os.lseek(fd, 0, os.SEEK_CUR), command, length))
        if len(positions) == 1:
            raise OSError(errno.EACCES, "busy")
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(locking=lock, LK_NBLCK=1, LK_UNLCK=2))
    with (tmp_path / "lock").open("w+b", buffering=0) as f:
        f.write(b"job")
        with pytest.raises(BlockingIOError):
            platform_io._windows_lock(f.fileno(), wait=False)
        assert f.tell() == 3
        platform_io._windows_lock(f.fileno())
        platform_io._windows_lock(f.fileno(), release=True)
        assert f.tell() == 3
    assert positions == [(1 << 30, op, 1) for op in (1, 1, 2)]


def test_venv_redirector_targets_only_matching_worker():
    child = Mock(pid=100, args=["python.exe", "-m", "worker", "job"])
    child.poll.return_value = None
    other, worker = Mock(pid=101), Mock(pid=102)
    other.cmdline.return_value = ["python.exe", "-m", "worker", "another"]
    worker.cmdline.return_value = ["python.exe", "-m", "worker", "job"]
    worker.ppid.return_value = other.ppid.return_value = child.pid
    parent = Mock()
    parent.children.return_value = [other, worker]
    actual = platform_io._redirected_worker(child, parent)
    handle = platform_io._WorkerHandle(child, actual)
    assert handle.pid == 102
    handle.terminate()
    worker.kill.assert_called_once()
    other.kill.assert_not_called()
    child.kill.assert_not_called()


def test_installer_includes_checked_bootstrap_and_constraints():
    install = (ROOT / "Windows/Install.cmd").read_text()
    assert re.search(r"-Algorithm SHA256\).Hash -ne '[0-9a-f]{64}'", install)
    assert "win_amd64.whl" in install and "--no-registry" in install
    assert "launcher\\install.py" in install
    assert "start.py" in (ROOT / "Windows/Start.cmd").read_text()
    assert "check_windows.py" in (ROOT / "Windows/Check.cmd").read_text()
    for app in common.APPS:
        pins = (ROOT / "requirements/locks" / f"{app}-windows-amd64.txt").read_text().splitlines()
        assert all("==" in line for line in pins)
        for package in ("psutil", "tzdata", "streamlit", "tiktoken"):
            assert any(pin.startswith(package + "==") for pin in pins)


def test_startup_check_rejects_busy_launcher(tmp_path):
    with pytest.raises(RuntimeError, match="three servers"):
        check_windows.check_startup("Setup or startup already in progress. Please wait.", tmp_path)


def test_package_audit_checks_windows_profile_paths():
    from check_package import windows_profile
    profile = b"D:" + b"\\Users" + b"\\Sample Account\\document.txt"
    for path in (profile, profile.replace(b"\\", b"\\\\"), profile.replace(b"\\", b"/")):
        assert windows_profile.search(path)
    assert not windows_profile.search(b"%LOCALAPPDATA%\\LLM-ABM")
