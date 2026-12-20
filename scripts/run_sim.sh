#!/usr/bin/env bash
# Gazebo (sunucu + GUI) ve PX4 SITL'i başlatır.
#   ./scripts/run_sim.sh            -> GUI'li
#   HEADLESS=1 ./scripts/run_sim.sh -> GUI'siz
set -e
source "$(dirname "$0")/env.sh"
LOG="$PROJ_DIR/logs"; mkdir -p "$LOG"

[ -f "$PROJ_DIR/worlds/yolo_test.sdf" ] || python3 "$PROJ_DIR/src/gen_world.py"

echo "[run_sim] Gazebo sunucusu başlatılıyor..."
gz sim -r -s -v 2 "${WORLD_FILE:-$PROJ_DIR/worlds/yolo_test.sdf}" > "$LOG/gz_server.log" 2>&1 &
echo $! > "$LOG/gz_server.pid"

if [ -z "$HEADLESS" ]; then
  echo "[run_sim] Gazebo GUI başlatılıyor..."
  gz sim -g --gui-config "$PROJ_DIR/scripts/gui.config" > "$LOG/gz_gui.log" 2>&1 &
  echo $! > "$LOG/gz_gui.pid"
fi

echo "[run_sim] PX4 SITL başlatılıyor (x500_yolo_0 modeline bağlanacak)..."
cd "$PX4_BUILD"
PX4_SYS_AUTOSTART=4001 \
PX4_SIM_MODEL=gz_x500 \
PX4_GZ_MODEL_NAME=x500_yolo_0 \
PX4_GZ_WORLD=yolo_test \
PX4_GZ_STANDALONE=1 \
  ./bin/px4 -d "$PX4_BUILD/etc" -w "$LOG/px4_rootfs" > "$LOG/px4.log" 2>&1 &
echo $! > "$LOG/px4.pid"
echo "[run_sim] Loglar: $LOG  (PX4 MAVLink: udp 14540 offboard / 14550 GCS)"
