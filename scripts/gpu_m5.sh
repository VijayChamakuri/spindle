#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
exec python3 bench/m5_run.py "$@"
