#!/usr/bin/env bash
# Simülasyonu seçilen YOLO modeliyle tek komutta açar:
#   ./simulasyon.sh yolov8n
#   ./simulasyon.sh yolo11n
#   ./simulasyon.sh yolo26n        (kısa yazım da olur: 8, 11, 26)
#
# Gazebo + PX4 açılır, drone 2 m'ye kalkıp askıda kalır ve modelin canlı tespit penceresi gelir.
# Tespit penceresinde q: pencereyi kapatır; terminalden başka model seçilebilir (simülasyon açık kalır).
# Terminalde Ctrl+C ya da q: her şeyi kapatır.
cd "$(dirname "$(readlink -f "$0")")" || exit 1

model_sec() {   # kullanıcı yazımı -> proje içindeki model adı
  case "$(tr -d ' _-' <<<"${1,,}")" in
    yolov8n|yolo8n|yolov8|yolo8|v8n|v8|8n|8)               MODEL=YOLOv8n ;;
    yolo11n|yolov11n|yolo11|yolov11|v11n|v11|11n|11)       MODEL=YOLO11n ;;
    yolo26n|yolov26n|yolo26|yolov26|v26n|v26|26n|26)       MODEL=YOLO26n ;;
    *) return 1 ;;
  esac
}

if ! model_sec "${1:-}"; then
  [ -n "${1:-}" ] && echo "Bilinmeyen model: $1"
  echo "Kullanım: ./simulasyon.sh <model>     model: yolov8n | yolo11n | yolo26n"
  exit 1
fi
[ -x .venv/bin/python ] || { echo "Python ortamı (.venv) yok; README'deki kurulumu yapın."; exit 1; }
if pgrep -f "^gz sim|bin/px4 -d" >/dev/null; then
  echo "Zaten açık bir simülasyon var. Önce kapatın: ./scripts/stop_sim.sh"; exit 1
fi

source scripts/env.sh
FLIGHT=
kapat() {
  trap - EXIT INT TERM
  echo; echo "Simülasyon kapatılıyor..."
  [ -n "$FLIGHT" ] && kill -TERM "$FLIGHT" 2>/dev/null
  sleep 1
  ./scripts/stop_sim.sh >/dev/null 2>&1
  rm -f logs/flight_ready
  echo "Kapandı."
  exit "${1:-0}"
}
trap 'kapat 0' EXIT INT TERM

mkdir -p logs; rm -f logs/flight_ready
echo "[1/3] Gazebo ve PX4 açılıyor (model: $MODEL)"
./scripts/run_sim.sh >/dev/null || kapat 1
sleep 8
echo "[2/3] Drone kalkıyor (yaklaşık yarım dakika)"
setsid python3 -u src/flight.py --alt 2.0 > logs/flight.log 2>&1 &
FLIGHT=$!
for _ in $(seq 90); do
  [ -f logs/flight_ready ] && break
  kill -0 "$FLIGHT" 2>/dev/null || break
  sleep 1
done
[ -f logs/flight_ready ] || { echo "Kalkış başarısız. Ayrıntı: logs/flight.log ve logs/px4.log"; kapat 1; }

while true; do
  echo "[3/3] $MODEL çalışıyor. Tespit penceresinde q: kapat / model değiştir, terminalde Ctrl+C: çıkış"
  scripts/py.sh -u src/live_detect.py --model "$MODEL" --demo 2>logs/live_detect.log \
    || echo "Tespit hata ile kapandı. Ayrıntı: logs/live_detect.log"
  while true; do
    read -rp "Sıradaki model (8 / 11 / 26, çıkış: q): " C || kapat 0
    [ "${C,,}" = q ] && kapat 0
    model_sec "$C" && break
  done
done
