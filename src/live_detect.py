#!/usr/bin/env python3
"""
Canlı (çevrim içi) test: seçilen YOLO modeli, PX4 SITL ile askıda duran drone'un kamerasından
gelen Gazebo görüntüsü üzerinde gerçek zamanlı çalışır.

* Tespitler (renkli kutu) ve yer gerçeği (beyaz ince kutu) görüntü üzerine çizilir.
* Anlık ve kümülatif Precision / Recall / F1 / Accuracy, FPS, insanın hareket fazı ekrana yazılır.
* --shot verildiğinde, insan belirlenen konumdan (--shot-y) yürüyerek geçerken ve model onu
  doğru tespit ettiğinde simülasyon DURAKLATILIR; Gazebo GUI 3B görünümünün ekran görüntüsü
  ve tespit karesi alınarak screenshots/ altına rapor görseli olarak birleştirilir.

Kullanım:  scripts/py.sh src/live_detect.py --model YOLO11n --duration 70 --shot --show
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

import metrics as M
from collect_dataset import actor_state
from gzcam import GzCamera, GzImageGrabber
from models_cfg import CONF_THR, IMGSZ, IOU_THR, MODELS, PERSON, ROOT, load

WORLD = "yolo_test"


def hex2bgr(h):
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def gz_service(service, reqtype, req, reptype="gz.msgs.Boolean", timeout=5000):
    return subprocess.run(["gz", "service", "-s", service, "--reqtype", reqtype, "--reptype", reptype,
                           "--timeout", str(timeout), "--req", req],
                          capture_output=True, text=True, env=os.environ).stdout


def set_pause(p):
    gz_service(f"/world/{WORLD}/control", "gz.msgs.WorldControl", f"pause: {'true' if p else 'false'}")


def gui_screenshot(directory):
    """Gazebo GUI'nin Screenshot eklentisi ile 3B görünümün PNG'sini alır, yolunu döndürür."""
    directory.mkdir(parents=True, exist_ok=True)
    before = set(directory.glob("*.png"))
    gz_service("/gui/screenshot", "gz.msgs.StringMsg", f'data: "{directory}"')
    for _ in range(50):
        new = set(directory.glob("*.png")) - before
        if new:
            time.sleep(0.3)
            return max(new, key=lambda p: p.stat().st_mtime)
        time.sleep(0.1)
    return None


def draw(img, dets, gts, color, name, stats, live, phase, st, ms):
    out = img.copy()
    for g in gts:
        x1, y1, x2, y2 = map(int, g)
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)
    for (x1, y1, x2, y2, c) in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, 2, cv2.LINE_AA)
        lbl = f"person {c:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (p1[0], p1[1] - th - 6), (p1[0] + tw + 6, p1[1]), color, -1)
        cv2.putText(out, lbl, (p1[0] + 3, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    # Üst bilgi şeridi
    cv2.rectangle(out, (0, 0), (out.shape[1], 50), (25, 25, 25), -1)
    cv2.putText(out, name, (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    cv2.putText(out, f"t={st:7.1f}s  {ms:5.1f} ms ({1000 / max(ms, 1e-3):4.1f} FPS)  faz: {phase}",
                (180, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(out, f"P={stats['precision']:.3f}  R={stats['recall']:.3f}  F1={stats['f1']:.3f}  "
                     f"Acc={stats['accuracy']:.3f}   (kare: {live})",
                (180, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(out, "beyaz: yer gercegi (Gazebo)", (10, out.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def compose(gui_png, det_img, name, color, stats):
    """Rapor görseli: solda Gazebo GUI 3B görünüm, sağda YOLO tespit karesi, altta metrikler."""
    H = 540
    gui = cv2.imread(str(gui_png)) if gui_png else None
    if gui is None:
        gui = np.full((H, 960, 3), 200, np.uint8)
    gui = cv2.resize(gui, (int(gui.shape[1] * H / gui.shape[0]), H))
    det = cv2.resize(det_img, (int(det_img.shape[1] * H / det_img.shape[0]), H))
    gap = np.full((H, 8, 3), 255, np.uint8)
    top = np.hstack([gui, gap, det])
    W = top.shape[1]

    def cap(text, w):
        bar = np.full((34, w, 3), 245, np.uint8)
        cv2.putText(bar, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
        return bar
    caps = np.hstack([cap("Gazebo Harmonic + PX4 SITL (x500, OFFBOARD askida)", gui.shape[1]), gap[:34],
                      cap(f"{name} tespiti - drone kamerasi 640x480", det.shape[1])])
    foot = np.full((44, W, 3), 25, np.uint8)
    cv2.putText(foot, name, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)
    cv2.putText(foot, f"Canli test kumulatif:  Precision={stats['precision']:.3f}   Recall={stats['recall']:.3f}   "
                      f"F1={stats['f1']:.3f}   Accuracy={stats['accuracy']:.3f}   (TP={stats['TP']} FP={stats['FP']} "
                      f"FN={stats['FN']} TN={stats['TN']})",
                (190, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([caps, top, foot])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="YOLO11n", choices=[m[0] for m in MODELS])
    ap.add_argument("--duration", type=float, default=70.0, help="Simülasyon süresi (s)")
    ap.add_argument("--show", action="store_true", help="OpenCV penceresinde göster")
    ap.add_argument("--shot", action="store_true", help="Rapor ekran görüntüsü al")
    ap.add_argument("--shot-y", type=float, default=-2.0, help="Ekran görüntüsü için insanın Y konumu (m)")
    ap.add_argument("--demo", action="store_true",
                    help="Sunum modu: pencere q/ESC ile kapanana dek sürer, results/canli değişmez")
    a = ap.parse_args()
    if a.demo:
        a.show, a.duration = True, float("inf")

    name, weights, hexcol = next(m for m in MODELS if m[0] == a.model)
    color = hex2bgr(hexcol)
    meta = json.loads((ROOT / "worlds" / "yolo_test_meta.json").read_text())
    model = load(weights)
    cam = GzCamera()
    shots_dir = ROOT / "screenshots"
    raw_dir = shots_dir / "ham"
    raw_dir.mkdir(parents=True, exist_ok=True)

    r = cam.get_pair(timeout=15)
    if r is None:
        raise SystemExit("Kamera görüntüsü alınamadı. Simülasyon çalışıyor mu? (scripts/run_sim.sh)")
    for _ in range(3):
        model.predict(r[1], imgsz=IMGSZ, conf=CONF_THR, classes=[PERSON], verbose=False, device="cpu")

    all_d, all_g, times = [], [], []
    t_start = r[0]
    shot_done = not a.shot
    prev_y = None
    win = f"{name} - canli tespit (q: kapat)" if a.demo else "YOLO canli test"
    if a.demo:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 800, 680)
        cv2.moveWindow(win, 1100, 60)       # Gazebo 3B görünümünü kapatmasın
    print(f"[live] {name} canlı test başladı ({'q ile kapanır' if a.demo else f'{a.duration:.0f} s'})")
    while True:
        r = cam.get_pair(timeout=10)
        if r is None:
            continue
        st, img, gts = r
        if st - t_start > a.duration and shot_done:
            break
        t0 = time.perf_counter()
        res = model.predict(img, imgsz=IMGSZ, conf=CONF_THR, classes=[PERSON], verbose=False, device="cpu")[0]
        ms = (time.perf_counter() - t0) * 1000
        dets = [(*map(float, b), float(c)) for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]
        all_d.append(dets)
        all_g.append(gts)
        times.append(ms)
        stats = M.evaluate(all_d, all_g, CONF_THR, IOU_THR)
        y, phase = actor_state(st, meta)
        vis = draw(img, dets, gts, color, name, stats, len(all_d), phase, st, ms)
        if a.show:
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if a.demo and (key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1):
                break

        # Ekran görüntüsü: insan --shot-y noktasını yürürken geçiyor ve doğru tespit edilmiş
        status = M.match_frame(dets, gts, IOU_THR)[0]
        crossing = prev_y is not None and (prev_y - a.shot_y) * (y - a.shot_y) <= 0 and y != prev_y
        if (not shot_done and phase == "yuruyor" and crossing and "tp" in status
                and st - t_start > 3):
            set_pause(True)
            time.sleep(1.0)
            gui_png = gui_screenshot(raw_dir / "gui")
            tag = name.lower()
            cv2.imwrite(str(raw_dir / f"{tag}_tespit_karesi.png"), vis)
            cv2.imwrite(str(raw_dir / f"{tag}_ham_kare.png"), img)
            if gui_png:
                gui_png = gui_png.rename(raw_dir / f"{tag}_gazebo_gui.png")
            fig = compose(gui_png, vis, name, color, stats)
            cv2.imwrite(str(shots_dir / f"{tag}_tespit.png"), fig)
            print(f"[live] Ekran görüntüsü kaydedildi: {shots_dir / f'{tag}_tespit.png'} (t={st:.1f}s, y={y:.2f} m)")
            set_pause(False)
            shot_done = True
        prev_y = y

    stats = M.evaluate(all_d, all_g, CONF_THR, IOU_THR)
    stats.update({"model": name, "frames": len(all_d), "latency_ms_mean": float(np.mean(times)),
                  "fps": 1000 / float(np.mean(times))})
    if not a.demo:      # sunum denemeleri rapordaki canlı test sonuçlarının üzerine yazmasın
        out = ROOT / "results" / "canli"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.json").write_text(json.dumps(stats, indent=2))
    print(f"[live] {name}: P={stats['precision']:.4f} R={stats['recall']:.4f} F1={stats['f1']:.4f} "
          f"Acc={stats['accuracy']:.4f} ({len(all_d)} kare, {stats['latency_ms_mean']:.1f} ms)")
    if a.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import os
    import sys
    main()
    sys.stdout.flush()
    os._exit(0)  # gz-transport pybind11 nesnelerinin kapanışta GIL hatası vermesini önler
