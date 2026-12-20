#!/usr/bin/env bash
# Sunum videosunu uçtan uca üretir: penceresiz simülasyon -> 30 s kayıt -> üç modeli yan yana
# gösteren videolar/karsilastirma.mp4. (Model başına ayrı video: scripts/py.sh src/render_videos.py)
#   ./scripts/record_video.sh                 tüm adımlar
#   RENDER_ONLY=1 ./scripts/record_video.sh   simülasyonu açmadan, son kayıttan videoyu yeniden üret
#   CPUS=0-15 ./scripts/record_video.sh       simülasyona ayrılan çekirdekler (varsayılan 8-13: verimli, sessiz)
set -e
cd "$(dirname "$0")/.."
source scripts/env.sh
QUIET=(nice -n 10 taskset -c "${CPUS:-8-13}")
export LP_NUM_THREADS=4 OMP_NUM_THREADS=4

if [ -z "$RENDER_ONLY" ]; then
  if pgrep -f "^gz sim|bin/px4 -d" >/dev/null; then
    echo "Açık bir simülasyon var; önce onu kapatın (./scripts/stop_sim.sh)"; exit 1
  fi
  python3 src/record_video.py hazirla
  V="$PROJ_DIR/logs/video"
  export GZ_SIM_RESOURCE_PATH="$V/models:$GZ_SIM_RESOURCE_PATH"
  rm -f logs/flight_ready
  FLIGHT=
  trap '[ -n "$FLIGHT" ] && kill -TERM $FLIGHT 2>/dev/null; sleep 3; ./scripts/stop_sim.sh' EXIT
  WORLD_FILE="$V/yolo_kayit.sdf" HEADLESS=1 "${QUIET[@]}" ./scripts/run_sim.sh
  sleep 15
  "${QUIET[@]}" python3 -u src/flight.py --alt 2.0 > logs/flight.log 2>&1 &
  FLIGHT=$!
  for _ in $(seq 60); do [ -f logs/flight_ready ] && break; sleep 2; done
  [ -f logs/flight_ready ] || { echo "Kalkış başarısız: logs/flight.log"; exit 1; }
  "${QUIET[@]}" scripts/py.sh -u src/record_video.py kaydet
  kill -TERM $FLIGHT 2>/dev/null || true; FLIGHT=
  sleep 3; ./scripts/stop_sim.sh; trap - EXIT
fi
# Üç model ayrı süreçlerde, aynı anda
export OMP_NUM_THREADS=4
PIDS=()
for M in YOLOv8n YOLO11n YOLO26n; do
  nice -n 10 scripts/py.sh -u src/render_comparison.py --tespit "$M" & PIDS+=($!)
done
for P in "${PIDS[@]}"; do wait "$P"; done
nice -n 10 scripts/py.sh -u src/render_comparison.py
