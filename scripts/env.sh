#!/usr/bin/env bash
# Ortak ortam değişkenleri: source scripts/env.sh
export PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
export PX4_BUILD="$PX4_DIR/build/px4_sitl_default"
# PX4'ün kendi gz ortamı (x500 modeli, PX4 gz eklentileri, server.config)
. "$PX4_BUILD/rootfs/gz_env.sh"
export GZ_SIM_RESOURCE_PATH="$PROJ_DIR/models:$PROJ_DIR/worlds:$GZ_SIM_RESOURCE_PATH"
export GZ_IP=127.0.0.1           # gz-transport yalnızca yerel ağda
export GZ_PARTITION=yolo_test
