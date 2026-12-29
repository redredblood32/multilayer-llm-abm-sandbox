"""Audit the Git index before staging a distribution. Never print matched secrets."""
from pathlib import Path
import ntpath
import re
import subprocess
import sys
from manifest import ROOT, digest, runtime

disallowed = re.compile(r'(?i)(?:^|/)(?:\.env[^/]*|llm API|\.venv|venv|\.claude|\.agents|__pycache__|runtime_data|Reflection_result|outputs|pre_simulation_projects|real_llm_runs|\.git|.*\.(?:env|db|sqlite3?|log|pem|key|pdf|docx|zip|pyc|patch|bundle))(?:/|$)')
secret = re.compile(rb'(?i)(?:\bsk-(?:or-v1-|proj-)?[a-zA-Z0-9_-]{24,}|gh[pousr]_[a-z0-9]{30,}|AIza[0-9a-z_-]{32}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY|/Users/(?!example/|x/)[A-Za-z0-9._-]+/|\bmain[ _-]code[ _-]?base\b|\b(?:api_key|apikey|api-key|password|access_token)["\x27]?\s*[:=]\s*["\x27][a-z0-9_+/=-]{24,}["\x27])')


windows_profile = re.compile(rb'(?i)\b[a-z]:[\\/]+Users[\\/]+(?!example[\\/]|x[\\/])[^\\/\r\n"<>|:?*]+[\\/]')


def check():
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().strip("\0").split("\0")
    errors = []
    for path in paths:
        f = ROOT / path
        if (disallowed.search(path) or (hasattr(ntpath, "isreserved") and ntpath.isreserved(path))
                or not f.is_file() or f.is_symlink() or f.stat().st_size > 5000000):
            errors.append(path)
        elif path != "tools/check_package.py":
            data = f.read_bytes()
            if secret.search(data) or windows_profile.search(data):
                errors.append(path)
    if len(set(s.casefold() for s in paths)) != len(paths):
        errors.append("case-colliding paths")
    expected = "".join(f"{digest(p)}  {p}\n" for p in sorted(paths) if runtime(p))
    if not expected or expected != (ROOT / "launcher/files.sha256").read_text():
        errors.append("stale launcher manifest")
    if errors:
        sys.exit("Please review these files before packaging:\n" + "\n".join(errors))
    print("Checked", len(paths), "paths and", len(expected.splitlines()), "installer inputs.")


if __name__ == "__main__":
    check()
