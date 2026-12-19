#!/usr/bin/env python3
"""
Test veri setini simülasyondan kaydeder.

Drone hedef irtifada sabitlendikten sonra (logs/flight_ready), RGB kamera karesi ile
segmentasyon maskesinden çıkarılan yer gerçeği kutularını AYNI simülasyon zaman damgasında eşleştirir ve
data/<isim>/ altına yazar:
    images/<stamp>.png        : kamera karesi (kayıpsız)
    labels/<stamp>.txt        : YOLO formatında yer gerçeği (sınıf 0 = person)
    annotations.json          : tüm kareler, piksel kutuları, insanın hareket fazı

Böylece üç model de BİREBİR aynı karelerle değerlendirilir (adil karşılaştırma).
"""
import argparse
import json
import time
from pathlib import Path

import cv2

from gzcam import GzCamera

ROOT = Path(__file__).resolve().parents[1]


def actor_state(t, meta):
    """Simülasyon zamanında insanın (y konumu, fazı) bilgisini waypoint'lerden hesaplar."""
    wps = meta["waypoints"]
    cycle = meta["cycle_s"]
    tc = t % cycle
    for (t0, x0, y0, a0), (t1, x1, y1, a1) in zip(wps, wps[1:]):
        if t0 <= tc <= t1:
            r = 0.0 if t1 == t0 else (tc - t0) / (t1 - t0)
            y = y0 + r * (y1 - y0)
            if abs(y1 - y0) > 1e-6:
                phase = "yuruyor"
            elif abs(a1 - a0) > 1e-6:
                phase = "donuyor"
            else:
                phase = "duruyor"
            return y, phase
    return wps[-1][2], "duruyor"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="test_10m")
    ap.add_argument("--cycles", type=float, default=2.0, help="Kaç tam yürüyüş döngüsü kaydedilsin")
    ap.add_argument("--no-wait", action="store_true", help="flight_ready bekleme")
    a = ap.parse_args()

    meta = json.loads((ROOT / "worlds" / "yolo_test_meta.json").read_text())
    out = ROOT / "data" / a.name
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    if not a.no_wait:
        print("[collect] Drone'un hedef irtifaya ulaşması bekleniyor...")
        while not (ROOT / "logs" / "flight_ready").exists():
            time.sleep(0.5)

    cam = GzCamera()
    duration = a.cycles * meta["cycle_s"]
    frames = []
    first = None
    print(f"[collect] Kayıt başladı: {duration:.0f} s simülasyon zamanı ({a.cycles} döngü)")
    while True:
        r = cam.get_pair(timeout=10)
        if r is None:
            print("[collect] Uyarı: 10 s boyunca kare gelmedi")
            continue
        st, img, boxes = r
        if first is None:
            first = st
        if st - first > duration:
            break
        h, w = img.shape[:2]
        name = f"{st:010.3f}"
        cv2.imwrite(str(out / "images" / f"{name}.png"), img)
        with open(out / "labels" / f"{name}.txt", "w") as f:
            for (x1, y1, x2, y2) in boxes:
                f.write(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                        f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        y, phase = actor_state(st, meta)
        frames.append({"stamp": st, "file": f"images/{name}.png", "gt": boxes,
                       "actor_y": round(y, 3), "phase": phase})
        if len(frames) % 25 == 0:
            n_pos = sum(1 for fr in frames if fr["gt"])
            print(f"[collect] {len(frames)} kare (insan görünen: {n_pos}) t={st - first:.1f}s")

    ann = {"world": meta, "image_size": [w, h], "frames": frames}
    (out / "annotations.json").write_text(json.dumps(ann, indent=1), encoding="utf-8")
    n_pos = sum(1 for fr in frames if fr["gt"])
    print(f"[collect] Bitti: {len(frames)} kare, {n_pos} pozitif, {len(frames) - n_pos} negatif -> {out}")


if __name__ == "__main__":
    import os
    import sys
    main()
    sys.stdout.flush()
    os._exit(0)  # gz-transport pybind11 nesnelerinin kapanışta GIL hatası vermesini önler
