"""Installation helpers for x64 Windows. Only the installer uses uv."""
import os
from pathlib import Path
import subprocess


def check_location(path):
    import ctypes
    if ctypes.windll.kernel32.GetDriveTypeW(path.anchor) != 3:
        raise ValueError("Choose a local fixed drive for LLM_ABM_HOME.")
    if "onedrive" in str(path).lower():
        raise ValueError("Choose a folder outside OneDrive for LLM_ABM_HOME.")


def python_executable(version):
    result = subprocess.check_output(
        [os.environ["LLM_ABM_UV"], "python", "find", "--no-config",
         "--managed-python", "--system", "--offline", version], encoding="utf-8")
    python = Path(result.strip()).resolve(strict=True)
    managed = Path(os.environ["UV_PYTHON_INSTALL_DIR"]).resolve(strict=True)
    if not python.is_relative_to(managed) or python.name.lower() != "python.exe":
        raise ValueError("The Python interpreter is outside the installation folder.")
    return python


def junction(link, target):
    """Directory junctions work for local folders without symlink privileges."""
    command = Path(os.environ["SystemRoot"]) / "System32" / "cmd.exe"
    # Expand quoted paths once inside cmd, with delayed expansion disabled.
    subprocess.run(r'cmd.exe /d /v:off /c mklink /J "%ABM_LINK%" "%ABM_TARGET%"',
                   executable=str(command), check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, ABM_LINK=str(link), ABM_TARGET=str(target)))
    if not link.is_junction() or not link.samefile(target):
        raise OSError(f"Cannot connect the app to its data folder: {link}")
