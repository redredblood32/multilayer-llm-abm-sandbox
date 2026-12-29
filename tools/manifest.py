"""Build the launcher input list from the reviewed distribution only."""
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def runtime(name):
    path = Path(name)
    return (path.parts[0] in {"presim", "sim", "reflection_engine", "shared_ui",
                              "shared_json_io", "simulation_artifacts", "launcher", "requirements",
                              "logo.jpeg", "BITA-main-page.png"}
            and not set(path.parts) & {"tests", "benchmarks", "scripts", "docs", "fixtures"}
            and not (path.name == "requirements.txt" and len(path.parts) > 2)
            and not path.name.startswith("test_") and path.name != "conftest.py"
            and name not in {"launcher/files.sha256", "requirements/tests.txt"})


def digest(path):
    file = ROOT / path
    if file.is_symlink() or not file.resolve().is_relative_to(ROOT):
        raise ValueError(path)
    return hashlib.sha256(file.read_bytes()).hexdigest()


if __name__ == "__main__":
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    files = [name for name in tracked if name and runtime(name)]
    if not files:
        raise SystemExit("Stage the reviewed source files first.")
    (ROOT / "launcher/files.sha256").write_text(
        "".join(f"{digest(name)}  {name}\n" for name in sorted(files)), encoding="utf-8", newline="\n")
    test_files = [name for name in tracked if name and name != 'tools/test-files.txt'
                  and name.split('/')[0] in {'sim','presim','reflection_engine','shared_ui','shared_json_io',
                                              'simulation_artifacts','tests','requirements','tools','launcher','Windows','macOS',
                                              'logo.jpeg','BITA-main-page.png'}]
    (ROOT / 'tools/test-files.txt').write_text(''.join(name + '\n' for name in sorted(test_files)), encoding='utf-8', newline='\n')
