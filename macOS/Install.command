#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
trap 'code=$?; if [ "$code" != 0 ]; then echo "Setup stopped. Check the message above and try Install again."; fi; if [ -t 0 ]; then read -r -p "Press Return to close. " _ || true; fi' EXIT
base="${LLM_ABM_HOME:-$HOME/Library/Application Support/LLM-ABM}"
mkdir -p "$base/python"
export UV_PYTHON_INSTALL_DIR="$base/python"
export PATH="/Library/Frameworks/Python.framework/Versions/3.13/bin:/Library/Frameworks/Python.framework/Versions/3.10/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v python3.13 >/dev/null || ! command -v python3.10 >/dev/null; then
    echo "Preparing local Python interpreters. Your system installation will be left alone."
    case "$(uname -m)" in
        arm64)
            url=https://files.pythonhosted.org/packages/84/62/82e86e03e111463ab224c132c0f0e6b649d98d22710b177fbc000d379103/uv-0.12.15-py3-none-macosx_11_0_arm64.whl
            sha=03b2c763f8b3c5595fa103221bc667e3af0146f8cb327aa06630ebcf5cfe16e9 ;;
        x86_64)
            url=https://files.pythonhosted.org/packages/18/73/b01ea8bbab093efb573fad02bed6d5c00a4ea0edccc4d2faa5303854dbda/uv-0.12.15-py3-none-macosx_10_12_x86_64.whl
            sha=a1499a507461774f222114732f145d50579e75a3fab0d91ee680c0ed04322552 ;;
        *) echo "Unsupported Mac processor."; exit 1 ;;
    esac
    tmp=$(mktemp -d "$base/bootstrap.XXXXXXXX")
    curl --fail --location --proto '=https' --retry 2 -o "$tmp/uv.zip" "$url"
    echo "$sha  $tmp/uv.zip" | shasum -a 256 -c -
    unzip -p "$tmp/uv.zip" '*/scripts/uv' > "$tmp/uv"
    chmod 700 "$tmp/uv"
    "$tmp/uv" python install --no-bin 3.10 3.13
    export PATH="$(dirname "$("$tmp/uv" python find --managed-python 3.10)")":"$(dirname "$("$tmp/uv" python find --managed-python 3.13)")":$PATH
fi
exec_python=$(command -v python3.13)
"$exec_python" -I -B launcher/install.py
