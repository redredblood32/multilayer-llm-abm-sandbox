"""Test a distribution in temporary workspaces. No API key or live project required."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "launcher"))
from common import WINDOWS, active_build, default_home, interpreter

SUITES = {
    "shared": ("sim", ".", ["shared_json_io/tests", "simulation_artifacts/tests", "tests"]),
    "presim": ("presim", "presim", ["tests", "test_gpt6_presim_models.py",
                                     "test_mistral4_presim_models.py", "test_openrouter_pathway_ui.py"]),
    "sim": ("sim", "sim", ["tests"]),
    "reflection": ("reflection_engine", ".", ["reflection_engine/tests",
                         "reflection_engine/rule_distillation_system/tests", "reflection_engine/emergence_mock/tests"]),
}


def windows_test_environment(home):
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "COMSPEC", "PATHEXT",
                                      "SYSTEMDRIVE", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS")
           if k in os.environ}
    env.update(USERPROFILE=str(home), LOCALAPPDATA=str(home / "Local"),
               APPDATA=str(home / "Roaming"), TEMP=str(home), TMP=str(home), PYTHONUTF8="1")
    for key in ("LOCALAPPDATA", "APPDATA"):
        Path(env[key]).mkdir(exist_ok=True)
    return env


def run(name, envs, tokens):
    app, cwd, targets = SUITES[name]
    python = interpreter(envs.parent, app)
    if not python.is_file():
        raise SystemExit(f"No environment at {python}. Run Install first.")
    with tempfile.TemporaryDirectory(prefix="llm-abm-test-") as scratch:
        tmp = Path(scratch)
        repo, home = tmp / "repo", tmp / "home"
        home.mkdir()
        for line in (ROOT / "tools/test-files.txt").read_text().splitlines():
            src = ROOT / line
            if src.is_symlink() or not src.resolve().is_relative_to(ROOT):
                raise ValueError(line)
            dst = repo / line
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
        dashboard = repo / "reflection_engine/emergence_mock"
        paths = [repo / "tools/offline", repo, repo / "sim", repo / "presim",
                 repo / "shared_json_io/src", dashboard, dashboard / "tests"]
        env = dict(PATH=os.pathsep.join([str(python.parent), os.environ["PATH"]]),
                   HOME=str(home), TMPDIR=str(home), LANG="en_US.UTF-8",
                   PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONNOUSERSITE="1",
                   TIKTOKEN_CACHE_DIR=str(tokens), PYTHONDONTWRITEBYTECODE="1",
                   STREAMLIT_BROWSER_GATHER_USAGE_STATS="false", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        if WINDOWS:
            env.update(windows_test_environment(home))
        print(f"Running {name} in an isolated workspace", flush=True)
        return subprocess.run([python, "-m", "pytest", "-q", "-ra", "--tb=short", *targets],
                              cwd=repo / cwd, env=env).returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", choices=[*SUITES, "all"], default="all")
    parser.add_argument("--build", type=Path)
    parser.add_argument("--prepare", action="store_true", help="Install pytest before running (requires package access).")
    args = parser.parse_args()
    suites = list(SUITES) if args.suite == "all" else [args.suite]
    if "reflection" in suites and not shutil.which("node"):
        sys.exit("Install Node.js for the dashboard tests and make node available on PATH.")
    if args.build is None:
        args.build = active_build(default_home())
        if args.build is None:
            sys.exit("Run Install first or supply --build.")
    envs = args.build / "environments"
    if args.prepare:
        for app in sorted({SUITES[name][0] for name in suites}):
            subprocess.run([interpreter(args.build, app), "-I", "-m", "pip", "install",
                            "-r", ROOT / "requirements/tests.txt"], check=True)
    results = {name: run(name, envs, args.build / "tokens") for name in suites}
    for name, status in results.items():
        print(name, "passed" if status == 0 else f"failed with status {status}")
    sys.exit(int(any(results.values())))
