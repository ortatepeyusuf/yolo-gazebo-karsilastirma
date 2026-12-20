#!/usr/bin/env python3
"""
logs/video/kareler altındaki ortak kayıttan model başına bir sunum videosu üretir
(videolar/<model>.mp4, 1920x1080, 25 fps).

Üstte gözlem kamerası + modelin drone kamerasındaki tespitleri; altta bu videodaki kümülatif
değerler ve üç modelin test seti (results/test_10m/metrikler.json) karşılaştırma tablosu.

Kullanım:  scripts/py.sh src/render_videos.py [--model YOLO11n] [--onizleme 12.0]
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import metrics as M
from collect_dataset import actor_state
from models_cfg import CONF_THR, IMGSZ, IOU_THR, MODELS, PERSON, ROOT, load

SRC = ROOT / "logs" / "video" / "kareler"
OUT = ROOT / "videolar"
W, H, HEAD, VIEW_H = 1920, 1080, 64, 676
DET_W, DET_H = 900, 675
DET_X = W - DET_W
OBS_W = 1000
PY = HEAD + VIEW_H                      # alt panelin başladığı satır
BG, CARD, INK, MUTED = (20, 22, 26), (33, 36, 42), (240, 241, 243), (160, 166, 175)
GOOD, BAD = (70, 200, 130), (240, 95, 85)
PHASE = {"yuruyor": "Yürüyor", "duruyor": "Duruyor", "donuyor": "Dönüyor"}


def font(size, bold=False):
    return ImageFont.truetype(f"/usr/share/fonts/truetype/noto/NotoSans-{'Bold' if bold else 'Regular'}.ttf", size)


F = {k: font(*v) for k, v in {"t": (30, True), "s": (20,), "sb": (20, True), "cap": (19, True), "n": (40, True),
                              "c": (25,), "cb": (25, True), "lbl": (21, True)}.items()}


def tr(x, nd=4):
    return f"{x:.{nd}f}".replace(".", ",")


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def background(name, color, summary):
    """Her karede aynı kalan kısım: başlık, görüntü etiketleri ve karşılaştırma tablosu."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 10, HEAD), fill=color)
    d.text((30, HEAD // 2), name, font=F["t"], fill=color, anchor="lm")
    d.text((190, HEAD // 2), "İnsan tespiti · Gazebo + PX4 SITL · drone 2 m irtifada, insan 10 m uzakta",
           font=F["s"], fill=MUTED, anchor="lm")
    # Sol kart: bu video
    d.rounded_rectangle((20, PY + 18, 780, H - 18), 12, fill=CARD)
    d.text((44, PY + 36), "BU VİDEODA (başlangıçtan bu ana kadar)", font=F["cap"], fill=MUTED)
    for i, t in enumerate(("Precision", "Recall", "F1-score", "Accuracy")):
        d.text((44 + i * 184, PY + 78), t, font=F["s"], fill=MUTED)
    # Sağ kart: test seti
    x0 = 800
    d.rounded_rectangle((x0, PY + 18, W - 20, H - 18), 12, fill=CARD)
    d.text((x0 + 24, PY + 36), "TEST SETİ SONUÇLARI (623 kare, güven en az 0,25, IoU en az 0,5)", font=F["cap"], fill=MUTED)
    cols = [("Precision", "precision", 4, max), ("Recall", "recall", 4, max), ("F1", "f1", 4, max),
            ("Accuracy", "accuracy", 4, max), ("AP50-95", "ap50_95", 4, max), ("ms/kare", "latency_ms_mean", 1, min)]
    cx = [x0 + 310 + i * 150 for i in range(6)]
    d.text((x0 + 40, PY + 94), "Model", font=F["s"], fill=MUTED, anchor="lm")
    for x, c in zip(cx, cols):
        d.text((x, PY + 94), c[0], font=F["s"], fill=MUTED, anchor="rm")
    for r, (n, _, hx) in enumerate(MODELS):
        y = PY + 146 + r * 54
        if n == name:
            d.rounded_rectangle((x0 + 16, y - 25, W - 36, y + 25), 8, fill=(54, 59, 69))
            d.rectangle((x0 + 16, y - 25, x0 + 22, y + 25), fill=color)
        d.text((x0 + 40, y), n, font=F["cb"], fill=rgb(hx), anchor="lm")
        for x, (_, key, nd, best) in zip(cx, cols):
            b = summary[n][key] == best(summary[m[0]][key] for m in MODELS)
            d.text((x, y), tr(summary[n][key], nd), font=F["cb" if b else "c"], fill=INK if b else MUTED, anchor="rm")
    d.text((x0 + 40, H - 36), "Kalın: sütundaki en iyi değer · süreler CPU'da ölçülmüştür", font=F["s"], fill=MUTED, anchor="lm")
    return im


def label(d, x, y, text, fill=(0, 0, 0)):
    l, t, r, b = d.textbbox((x + 10, y + 5), text, font=F["lbl"])
    d.rectangle((x, y, r + 10, b + 7), fill=fill)
    d.text((x + 10, y + 5), text, font=F["lbl"], fill=(255, 255, 255))


def compose(bg, obs, drone, dets, gts, stats, state, color, t, duration, phase):
    im = bg.copy()
    im.paste(Image.fromarray(obs[:, :, ::-1]), (0, HEAD))
    k = DET_W / drone.shape[1]
    im.paste(Image.fromarray(cv2.resize(drone, (DET_W, DET_H), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]), (DET_X, HEAD))
    d = ImageDraw.Draw(im)

    def box(b, c, w):
        d.rectangle((DET_X + b[0] * k, HEAD + b[1] * k, DET_X + b[2] * k, HEAD + b[3] * k), outline=c, width=w)
    for g in gts:
        box(g, (255, 255, 255), 2)
    for b in dets:
        box(b, color, 4)
        txt = f"insan {tr(b[4], 2)}"
        tw = d.textlength(txt, font=F["lbl"]) + 20
        x = min(max(DET_X, DET_X + b[0] * k), W - tw)
        label(d, x, HEAD + b[1] * k - 38, txt, color)
    label(d, 0, HEAD, "Dış görünüm (Gazebo)")
    label(d, DET_X, HEAD, "Drone kamerası + model tespiti")
    label(d, DET_X, PY - 38, "Beyaz kutu: gerçek konum · Renkli kutu: modelin tespiti")
    d.text((W - 24, HEAD // 2), f"{tr(t, 2)} s / {duration:.0f} s", font=F["t"], fill=INK, anchor="rm")
    d.rectangle((0, HEAD - 4, W * t / duration, HEAD - 1), fill=color)
    for i, key in enumerate(("precision", "recall", "f1", "accuracy")):
        d.text((44 + i * 184, PY + 104), tr(stats[key]), font=F["n"], fill=INK)
    txt, c = state
    d.ellipse((44, PY + 190, 62, PY + 208), fill=c)
    d.text((74, PY + 199), txt, font=F["cb"], fill=INK, anchor="lm")
    d.text((756, PY + 199), f"İnsan: {PHASE[phase]}", font=F["c"], fill=MUTED, anchor="rm")
    d.text((44, PY + 248), f"Doğru tespit (TP): {stats['TP']}     Yanlış tespit (FP): {stats['FP']}", font=F["s"], fill=INK, anchor="lm")
    d.text((44, PY + 282), f"Kaçırılan (FN): {stats['FN']}     İnsan yok, tespit yok (TN): {stats['TN']}", font=F["s"], fill=INK, anchor="lm")
    return np.asarray(im)


def frame_state(dets, gts):
    status, _, fn, n = M.match_frame(dets, gts, IOU_THR)
    if "fp" in status:
        return "Yanlış tespit", BAD
    if fn:
        return "İnsan kaçırıldı", BAD
    if "tp" in status:
        return "İnsan doğru tespit edildi", GOOD
    return "Kadrajda insan yok, tespit yok" if not gts else "İnsan kadraj kenarında", MUTED


def main():
    # Ultralytics OMP_NUM_THREADS'i ezip süreç başına 8 iş parçacığı açar; paralel süreçler birbirini boğar
    import ultralytics.utils.torch_utils as tu
    tu.NUM_THREADS = int(os.environ.get("OMP_NUM_THREADS", tu.NUM_THREADS))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=[m[0] for m in MODELS], help="Yalnızca bu model (varsayılan: üçü)")
    ap.add_argument("--onizleme", type=float, help="Video yerine bu saniyenin PNG karesini üret")
    a = ap.parse_args()
    rec = json.loads((SRC / "kareler.json").read_text())
    meta = json.loads((ROOT / "worlds" / "yolo_test_meta.json").read_text())
    summary = json.loads((ROOT / "results" / "test_10m" / "metrikler.json").read_text())
    summary = {r["model"]: r for r in summary["summary"]}
    OUT.mkdir(exist_ok=True)
    for name, weights, hx in MODELS:
        if a.model and name != a.model:
            continue
        color, model = rgb(hx), load(weights)
        bg = background(name, color, summary)
        ff = None
        if a.onizleme is None:
            dst = OUT / f"{name.lower()}.mp4"
            ff = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                 "-r", str(rec["fps"]), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                 "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
        all_d, all_g = [], []
        for fr in rec["frames"]:
            st, gts = fr["stamp"], [tuple(g) for g in fr["gt"]]
            t = st - rec["t0"]
            img = cv2.imread(str(SRC / "drone" / f"{st:010.3f}.png"))
            if a.onizleme is not None and t < a.onizleme - 1:
                continue
            res = model.predict(img, imgsz=IMGSZ, conf=CONF_THR, classes=[PERSON], verbose=False, device="cpu")[0]
            dets = [(*map(float, b), float(c)) for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]
            all_d.append(dets)
            all_g.append(gts)
            if ff is None and t < a.onizleme:
                continue
            stats = M.evaluate(all_d, all_g, CONF_THR, IOU_THR)
            obs = cv2.imread(str(SRC / "gozlem" / f"{st:010.3f}.jpg"))
            out = compose(bg, obs, img, dets, gts, stats, frame_state(dets, gts), color, t, rec["duration"],
                          actor_state(st, meta)[1])
            if ff is None:
                p = ROOT / "logs" / "video" / f"onizleme_{name.lower()}.png"
                Image.fromarray(out).save(p)
                print(f"[video] {p}")
                break
            ff.stdin.write(out.tobytes())
            if len(all_d) % 150 == 0:
                print(f"[video] {name}: {len(all_d)}/{len(rec['frames'])} kare", flush=True)
        if ff:
            ff.stdin.close()
            if ff.wait():
                raise SystemExit(f"ffmpeg hatası ({name})")
            (ROOT / "logs" / "video" / f"{name}.json").write_text(json.dumps(stats, indent=2))
            print(f"[video] {dst}  P={stats['precision']:.4f} R={stats['recall']:.4f} F1={stats['f1']:.4f} "
                  f"Acc={stats['accuracy']:.4f} TP={stats['TP']} FP={stats['FP']} FN={stats['FN']} TN={stats['TN']}", flush=True)


if __name__ == "__main__":
    main()
