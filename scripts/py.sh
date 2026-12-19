#!/usr/bin/env bash
# Proje Python'unu (venv) Gazebo ortam değişkenleriyle çalıştırır: scripts/py.sh src/xxx.py [args]
source "$(dirname "$0")/env.sh"
export PYTHONPATH="$PROJ_DIR/src:$PYTHONPATH"
exec "$PROJ_DIR/.venv/bin/python" "$@"
