#!/bin/bash
# Thin wrapper: the real script is the cross-platform scripts/download_data.py
exec python3 "$(dirname "$0")/download_data.py" "$@"
