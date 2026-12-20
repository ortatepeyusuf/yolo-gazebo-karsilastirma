# YOLO Ailesi Nano Modellerinin Gazebo + PX4 SITL Ortamında Karşılaştırılması

Disiplinlerarası Mühendislik Projesi: **YOLOv8n**, **YOLO11n** ve **YOLO26n** modellerinin,
PX4 SITL ile uçan bir drone'un kamerasından, sabit uzaklıkta sağa-sola yürüyüp duran bir
insanı tespit etme başarımı karşılaştırılır. Kullanılan metrikler: **Precision, Recall,
F1-score, Accuracy** (ek olarak AP50, AP50-95, ortalama IoU ve çıkarım süresi).

## Senaryo

| Öğe | Değer |
|---|---|
| Simülatör | Gazebo Harmonic (gz-sim 8) |
| Uçuş yazılımı | PX4 v1.17 SITL, x500 quadrotor, OFFBOARD modu (pymavlink) |
| Drone konumu | Orijin, **2 m** irtifada askıda, burnu insana dönük (yaw Gazebo'dan okunarak düzeltilir) |
| Kamera | İleri bakan RGB, 640×480, HFOV 1.2 rad (68.8°), 5 Hz |
| Yer gerçeği | Aynı pozda **semantik segmentasyon kamerası**; insan maskesinin sıkı kutusu |
| İnsan | Gazebo *actor* (yürüme animasyonu), drone'dan **sabit 10 m** uzakta |
| Hareket | Yalnızca yatay (Y ekseni): 0 → +5 m (dur) → −5 m (dur) → +8.5 m (dur, kadraj dışı) → −8.5 m (dur, kadraj dışı) → 0 ; 1.1 m/s, uçlarda 2.5 s bekleme, döngü 62.3 s |
| Dikkat dağıtıcılar | Kutular, insan boyunda dar sarı kutu, direk, ağaçlar, duvar (FP üretebilecek nesneler) |

Kadraj dışına çıkılan ±8.5 m anları, "insan yok" (negatif) kareler üretir; böylece
Accuracy hesabındaki **TN** (doğru negatif) anlamlı hale gelir.

## Klasör yapısı

```
models/x500_yolo/      PX4 x500 + RGB kamera + segmentasyon kamerası (özel model)
worlds/yolo_test.sdf   Test dünyası (src/gen_world.py ile üretilir) + _meta.json (yörünge)
simulasyon.sh          Simülasyonu seçilen modelle tek komutta açar
scripts/
  record_video.sh      Sunum videolarını üretir
  run_experiment.sh    TÜM deneyi uçtan uca çalıştırır
  run_sim.sh/stop_sim.sh  Gazebo (sunucu+GUI) ve PX4 SITL'i başlat/durdur
  gui.config           Gazebo GUI düzeni (3B görünüm + drone kamerası paneli + screenshot)
  env.sh, py.sh        Ortam değişkenleri / proje Python'u ile çalıştırma
src/
  gen_world.py         Parametrik dünya üretici (mesafe, genlik, hız, bekleme)
  flight.py            PX4 OFFBOARD kalkış, sabit askı, yaw düzeltme, iniş
  gzcam.py             gz-transport: RGB + segmentasyon eşleştirme, GT kutusu çıkarımı
  collect_dataset.py   Senkron kare + GT kaydı (YOLO formatı + annotations.json)
  live_detect.py       Canlı tespit, anlık metrikler, rapor ekran görüntüsü
  record_video.py      Sunum videoları için ortak kare kaydı
  render_comparison.py Üç modeli yan yana gösteren video
  render_videos.py     Ortak kayıttan model başına metrikli video
  evaluate.py          Aynı veri seti üzerinde 3 modelin karşılaştırması + grafikler
  metrics.py           TP/FP/FN/TN, P/R/F1/Accuracy, AP hesapları
  models_cfg.py        Model listesi, eşikler
weights/               yolov8n.pt, yolo11n.pt, yolo26n.pt (otomatik indirilir)
data/test_10m/         Kaydedilen test veri seti
results/test_10m/      metrikler.csv/json/md, grafikler, kare bazında CSV'ler
results/canli/         Canlı test metrikleri (model başına JSON)
screenshots/           Rapor için ekran görüntüleri (her model için bir tespit anı)
```

## Kurulum (bir kez)

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install ultralytics opencv-python pymavlink matplotlib pandas
```
Gerekenler: Gazebo Harmonic + `python3-gz-transport13`, derlenmiş PX4
(`~/PX4-Autopilot`, `make px4_sitl`). PX4 başka yerdeyse: `export PX4_DIR=/yol/PX4-Autopilot`.

## Simülasyonu tek komutla açma

```bash
./simulasyon.sh yolov8n      # veya yolo11n, yolo26n (kısaca 8, 11, 26)
```
Gazebo ve PX4 açılır, drone kalkıp askıda kalır ve seçilen modelin canlı tespit penceresi gelir.
Tespit penceresinde `q` ile pencere kapanır ve simülasyon açıkken başka model seçilebilir;
terminalde `Ctrl+C` her şeyi kapatır. Bu mod `results/` altındaki sonuçları değiştirmez.

## Sunum videoları

```bash
./scripts/record_video.sh                 # 30 s kayıt (penceresiz) + karşılaştırma videosu
RENDER_ONLY=1 ./scripts/record_video.sh   # son kayıttan yalnızca videoyu yeniden üret
```
`videolar/karsilastirma.mp4`: ekran üçe bölünür ve modeller sırayla (v8n, 11n, 26n) insanın aynı
~10 s'lik gidiş-gelişini izler; bölümü biten modelin metrikleri altında açılır, en sonda ortalama metrik tablosu gelir. Üç model aynı karelerde çalıştırılır.
Model başına ayrı, ayrıntılı video için: `scripts/py.sh src/render_videos.py`.

## Çalıştırma (deney)

```bash
./scripts/run_experiment.sh          # 10 m'de tüm deney (~15 dk, CPU)
./scripts/run_experiment.sh 15       # farklı sabit mesafe ile
SHOW=1 ./scripts/run_experiment.sh   # canlı tespit penceresi açık
KEEP_SIM=1 ./scripts/run_experiment.sh  # bitince simülasyonu kapatma
```

Adım adım:
```bash
./scripts/run_sim.sh                                   # Gazebo + GUI + PX4
source scripts/env.sh && python3 src/flight.py &       # kalkış ve askı
scripts/py.sh src/collect_dataset.py --name test_10m   # veri seti
scripts/py.sh src/live_detect.py --model YOLO26n --show --shot   # canlı test
scripts/py.sh src/evaluate.py --data data/test_10m     # karşılaştırma
./scripts/stop_sim.sh
```

## Değerlendirme yöntemi

* Üç model **birebir aynı karelerde** çalıştırılır (adil karşılaştırma), yalnızca COCO
  `person` sınıfı, giriş 640 px, CPU.
* Çalışma noktası: güven eşiği **0.25** (Ultralytics varsayılanı), eşleşme için **IoU ≥ 0.5**.
* Eşleştirme: tespitler skora göre sıralanır, en iyi eşleşmemiş GT'ye açgözlü atanır (COCO tarzı).

| Terim | Tanım |
|---|---|
| TP | GT ile IoU ≥ 0.5 eşleşen tespit |
| FP | Hiçbir GT ile eşleşmeyen tespit (ör. kutu/direk insan sanıldı ya da kötü konumlu kutu) |
| FN | Kaçırılan GT |
| TN | İnsanın kadrajda olmadığı ve modelin hiçbir şey tespit etmediği kare |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2·P·R / (P + R) |
| Accuracy | (TP + TN) / (TP + TN + FP + FN) |

Kadraj kenarında çok küçük bir parçası görünen insan (genişlik < 6 px veya yükseklik < 20 px)
"ignore" sayılır. Ek olarak güven eşiği taraması, PR eğrisi, AP50/AP50-95 ve insanın
**yürürken / dururken / dönerken** fazlarına göre ayrı metrikler raporlanır.

## Notlar

* Yer gerçeği neden segmentasyondan? Gazebo `boundingbox_camera`, animasyonlu (skinned)
  actor için iskelet tabanlı gevşek/kaymış kutu üretiyor; segmentasyon maskesi ise RGB
  görüntüdeki insan pikselleriyle birebir örtüşüyor.
* Bu makinede NVIDIA sürücüsü yüklü olmadığından hem render (llvmpipe) hem çıkarım CPU'da
  yapılır; mutlak süre değerleri GPU'lu sistemde çok daha düşük olur, modeller arası oran
  yine de karşılaştırılabilir.
