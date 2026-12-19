#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec "${PYTHON:-python}" build_figures.py "$@"
