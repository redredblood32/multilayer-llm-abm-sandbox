"""Native destination-folder selection for the locally launched Reflection UI."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys


class FolderChooserError(RuntimeError):
    """The system chooser could not return a usable destination."""


_MAC_SCRIPT = '''
on run argv
    activate
    try
        set chosenFolder to choose folder with prompt "Save Reflection workbooks in:" default location (POSIX file (item 1 of argv))
        return POSIX path of chosenFolder
    on error number -128
        return ""
    end try
end run
'''

_WINDOWS_SCRIPT = '''
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = 'Save Reflection workbooks in:'
$dialog.SelectedPath = $env:REFLECTION_EXPORT_INITIAL_FOLDER
$selection = $null
try {
    if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        $selection = $dialog.SelectedPath
    }
} finally {
    $dialog.Dispose()
}
ConvertTo-Json -InputObject $selection -Compress
'''


def _initial_folder(location: Path | str | None) -> Path:
    """Use an existing ancestor when the manually entered destination is missing."""
    try:
        path = Path(location or Path.home()).expanduser().resolve()
        for candidate in (path, *path.parents):
            if candidate.is_dir():
                return candidate
    except (OSError, RuntimeError, ValueError):
        pass
    return Path.home()


def choose_folder(location: Path | str | None = None) -> Path | None:
    """Open the host OS chooser; cancellation returns None without changing state.

    GUI work stays outside Streamlit's script thread. Paths are passed as argv or
    environment data, never interpolated into AppleScript, PowerShell, or a shell.
    """
    initial = _initial_folder(location)
    environment = None
    if sys.platform == "darwin":
        command = ["/usr/bin/osascript", "-e", _MAC_SCRIPT, str(initial)]
    elif sys.platform == "win32":
        script = base64.b64encode(_WINDOWS_SCRIPT.encode("utf-16-le")).decode("ascii")
        command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-EncodedCommand", script]
        environment = {**os.environ, "REFLECTION_EXPORT_INITIAL_FOLDER": str(initial)}
    else:
        raise FolderChooserError("The system folder chooser is unavailable on this platform.")
    try:
        result = subprocess.run(
            command, capture_output=True, encoding="utf-8-sig", check=True,
            timeout=300, env=environment,
        )
        if sys.platform == "win32":
            selected = json.loads(result.stdout)
        else:
            # Remove only osascript's record separator, preserving folder whitespace.
            selected = result.stdout.removesuffix("\n")
        if selected is None or selected == "":
            return None
        if not isinstance(selected, str) or not Path(selected).is_absolute():
            raise ValueError("The chooser did not return an absolute folder path.")
        folder = Path(selected).resolve(strict=True)
        if not folder.is_dir():
            raise ValueError("The selected location is not a folder.")
        return folder
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise FolderChooserError("The system folder chooser could not select a folder.") from exc
