#!/usr/bin/env python3
"""
Sunum videoları için simülasyondan kare kaydeder (modelden bağımsız, tek uçuş).

  hazirla : kayıt dünyasını üretir. worlds/yolo_test.sdf ile aynı sahne; yalnızca kameralar 25 Hz
            ve gözlem kamerası video yerleşimine uygun çözünürlükte.
  kaydet  : yürüyüş döngüsünün --start anından itibaren --duration saniyelik drone kamerası,
            gözlem kamerası ve yer gerçeği kutularını aynı zaman damgalarıyla logs/video/ altına yazar.

Üç modelin videosu bu ortak karelerden üretilir (src/render_videos.py).
"""
import argparse
import json
import os
import queue
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "video"
FPS = 25
OBS_W, OBS_H = 1000, 676


def replace_n(text, old, new, n):
    if text.count(old) != n:
        raise SystemExit(f"Beklenen metin {n} kez bulunamadı: {old!r} ({text.count(old)})")
    return text.replace(old, new)


def prepare():
    mdl = OUT / "models" / "x500_yolo_kayit"
    shutil.rmtree(mdl, ignore_errors=True)
    shutil.copytree(ROOT / "models" / "x500_yolo", mdl)
    sdf = (mdl / "model.sdf").read_text(encoding="utf-8")
    sdf = replace_n(sdf, "<update_rate>5</update_rate>", f"<update_rate>{FPS}</update_rate>", 2)
    (mdl / "model.sdf").write_text(sdf, encoding="utf-8")

    w = (ROOT / "worlds" / "yolo_test.sdf").read_text(encoding="utf-8")
    w = replace_n(w, "model://x500_yolo<", "model://x500_yolo_kayit<", 1)
    w = replace_n(w, "<update_rate>2</update_rate>", f"<update_rate>{FPS}</update_rate>", 1)
    w = replace_n(w, "<width>960</width><height>540</height>",
                  f"<width>{OBS_W}</width><height>{OBS_H}</height>", 1)
    (OUT / "yolo_kayit.sdf").write_text(w, encoding="utf-8")
    print(f"[kayit] {OUT / 'yolo_kayit.sdf'} hazır")


def record(start, duration):
    import cv2
    from gzcam import GT_TOPIC, IMAGE_TOPIC, OBSERVER_TOPIC, Image, Node, _stamp, image_to_bgr, mask_to_boxes
    from gz.msgs10.clock_pb2 import Clock

    meta = json.loads((ROOT / "worlds" / "yolo_test_meta.json").read_text())
    cycle = meta["cycle_s"]
    frames_dir = OUT / "kareler"
    shutil.rmtree(frames_dir, ignore_errors=True)
    for s in ("drone", "gozlem"):
        (frames_dir / s).mkdir(parents=True)

    node, sim = Node(), {"t": None}

    def on_clock(m):
        sim["t"] = m.sim.sec + m.sim.nsec * 1e-9

    node.subscribe(Clock, "/world/yolo_test/clock", on_clock)
    while sim["t"] is None:
        time.sleep(0.05)
    k = int((sim["t"] + 3 - start) // cycle) + 1
    t0 = round(round((k * cycle + start) * FPS) / FPS, 3)
    t1 = t0 + duration
    print(f"[kayit] simülasyon t={sim['t']:.1f} s; pencere {t0:.2f} - {t1:.2f} s", flush=True)
    # Kameralar yalnızca abone varken render edilir; pencereye 1 s kalana dek abone olma
    while sim["t"] < t0 - 1.0:
        time.sleep(0.02)

    q, got, lock = queue.Queue(), {"drone": set(), "gozlem": set()}, threading.Lock()
    gts = {}

    def inside(st):
        return t0 - 1e-4 <= st < t1 - 1e-4

    def saver(kind):
        def cb(msg):
            st = _stamp(msg.header)
            if inside(st):
                q.put((kind, st, image_to_bgr(msg)))
        return cb

    def on_gt(msg):
        st = _stamp(msg.header)
        if inside(st):
            gts[st] = mask_to_boxes(msg)

    def writer():
        while True:
            kind, st, img = q.get()
            if kind == "drone":      # YOLO girdisi: kayıpsız
                cv2.imwrite(str(frames_dir / kind / f"{st:010.3f}.png"), img)
            else:
                cv2.imwrite(str(frames_dir / kind / f"{st:010.3f}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 96])
            with lock:
                got[kind].add(st)
            q.task_done()

    for _ in range(2):
        threading.Thread(target=writer, daemon=True).start()
    node.subscribe(Image, IMAGE_TOPIC, saver("drone"))
    node.subscribe(Image, OBSERVER_TOPIC, saver("gozlem"))
    node.subscribe(Image, GT_TOPIC, on_gt)

    wall, last = time.monotonic(), 0
    while sim["t"] < t1 + 0.3:
        time.sleep(0.5)
        if time.monotonic() - last > 20:
            last = time.monotonic()
            print(f"[kayit] {max(0, sim['t'] - t0):5.1f}/{duration:.0f} s  ({len(got['drone'])} kare)", flush=True)
        if time.monotonic() - wall > 1800:
            raise SystemExit("Kayıt 30 dakikada bitmedi")
    time.sleep(1)
    q.join()

    common = sorted(got["drone"] & got["gozlem"] & set(gts))
    want = int(round(duration * FPS))
    info = {"t0": t0, "duration": duration, "fps": FPS, "cycle_start": start,
            "frames": [{"stamp": s, "gt": gts[s]} for s in common]}
    (frames_dir / "kareler.json").write_text(json.dumps(info), encoding="utf-8")
    print(f"[kayit] {len(common)}/{want} eşleşmiş kare (drone {len(got['drone'])}, gözlem {len(got['gozlem'])}, "
          f"yer gerçeği {len(gts)}), {time.monotonic() - wall:.0f} s sürdü", flush=True)
    return 0 if len(common) == want else 2


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("islem", choices=["hazirla", "kaydet"])
    p.add_argument("--start", type=float, default=4.5, help="Yürüyüş döngüsü içindeki başlangıç (s)")
    p.add_argument("--duration", type=float, default=30.0, help="Video süresi (s)")
    a = p.parse_args()
    if a.islem == "hazirla":
        OUT.mkdir(parents=True, exist_ok=True)
        prepare()
    else:
        rc = record(a.start, a.duration)
        sys.stdout.flush()
        os._exit(rc)  # gz-transport kapanış hatasını önler
