#!/bin/bash
set -eu
base="${LLM_ABM_HOME:-$HOME/Library/Application Support/LLM-ABM}"
start="$base/current/environments/sim/bin/python"
if [ ! -x "$start" ]; then
    echo 'Double-click Install first to finish setting up your applications.'
    read -r -p 'Press Return to close. ' _ || true
    exit 1
fi
if ! "$start" -I "$base/current/app/launcher/start.py"; then
    echo "Startup failed. Please retry Install to check your setup."
    read -r -p 'Press Return to close. ' _ || true
    exit 1
fi
