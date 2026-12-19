#!/usr/bin/env bash
# Tüm deneyi uçtan uca çalıştırır:
#   1) Gazebo + PX4 SITL   2) OFFBOARD kalkış (sabit askı)   3) Veri seti kaydı
#   4) Her model için canlı test + rapor ekran görüntüsü   5) İniş, simülasyonu kapatma
#   6) Aynı veri seti üzerinde çevrimdışı karşılaştırmalı değerlendirme (metrikler + grafikler)
#
# Kullanım: ./scripts/run_experiment.sh [mesafe_m]     (varsayılan 10)
set -e
cd "$(dirname "$0")/.."
DIST="${1:-10}"
NAME="test_${DIST}m"
source scripts/env.sh

echo "== Dünya üretiliyor (mesafe=${DIST} m)"
python3 src/gen_world.py --dist "$DIST"

echo "== Simülasyon başlatılıyor"
./scripts/stop_sim.sh >/dev/null 2>&1 || true
rm -f logs/flight_ready
./scripts/run_sim.sh
sleep 15

echo "== PX4 OFFBOARD kalkış"
python3 -u src/flight.py --alt 2.0 > logs/flight.log 2>&1 &
FLIGHT_PID=$!
for i in $(seq 1 60); do [ -f logs/flight_ready ] && break; sleep 2; done
[ -f logs/flight_ready ] || { echo "Kalkış başarısız, logs/flight.log"; exit 1; }
cat logs/flight.log

echo "== Veri seti kaydı ($NAME)"
rm -rf "data/$NAME"
scripts/py.sh -u src/collect_dataset.py --name "$NAME" --cycles 2

echo "== Canlı testler ve ekran görüntüleri"
for M in YOLOv8n YOLO11n YOLO26n; do
  scripts/py.sh -u src/live_detect.py --model "$M" --duration 62 --shot --shot-y -2.0 ${SHOW:+--show}
done

echo "== İniş ve kapatma"
kill -TERM "$FLIGHT_PID" 2>/dev/null || true
sleep 8
[ -n "$KEEP_SIM" ] || ./scripts/stop_sim.sh

echo "== Çevrimdışı değerlendirme"
scripts/py.sh -u src/evaluate.py --data "data/$NAME"
