#!/usr/bin/env python3
"""
Üç modeli tek ekranda yan yana gösteren sunum videosu (videolar/karsilastirma.mp4, 1920x1080).

Modeller soldan sağa SIRAYLA oynar: her biri insanın aynı gidiş-gelişini (~10 s) izler. Bölümü
biten modelin test setindeki (results/test_10m/metrikler.json) metrikleri altında açılır; en sonda
üç modelin ortalama metrikleri tam ekran tabloda gösterilir.

Yalnızca yürüyüşün orta bölümü (|y| <= EDGE) kullanılır: uç noktalarda Gazebo'nun eğrisel yörünge
ara değerlemesi insanı donuk pozda kaydırdığından durma/dönme kareleri videoya alınmaz.

  1) tespit: scripts/py.sh src/render_comparison.py --tespit YOLO11n   (model başına; paralel çalışabilir)
  2) video : scripts/py.sh src/render_comparison.py                    (tespitler hazırsa çıkarım yapmaz)
"""
import argparse
import json
import math
import os
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from models_cfg import CONF_THR, IMGSZ, MODELS, PERSON, ROOT, load
from render_videos import BG, CARD, H, INK, MUTED, SRC, W, font, frame_state, label, rgb, tr

CACHE = ROOT / "logs" / "video"
DST = ROOT / "videolar" / "karsilastirma.mp4"
COL, GAP, VH = 632, 12, 474             # sütun genişliği, ara, görüntü yüksekliği (4:3)
HEAD, NAME = 64, 58
DONE_S = 3                              # üç sütun da bitmiş hâlde bekleme (s)
FINAL_S = 8                             # kapanış tablosunun süresi (s)
EDGE = 3.25                             # m; gidiş-geliş +EDGE -> -EDGE -> +EDGE
VY = HEAD + NAME                        # görüntünün başladığı satır
ROWS = [("Precision", "precision", 4, max), ("Recall", "recall", 4, max), ("F1-score", "f1", 4, max),
        ("Accuracy", "accuracy", 4, max), ("AP50-95", "ap50_95", 4, max),
        ("Süre (ms/kare)", "latency_ms_mean", 1, min)]
FT, FN, FS, FSB, FR, FV, FL = (font(28, True), font(34, True), font(20), font(24, True), font(25),
                               font(30, True), font(21, True))


def detect(name):
    import ultralytics.utils.torch_utils as tu
    tu.NUM_THREADS = int(os.environ.get("OMP_NUM_THREADS", tu.NUM_THREADS))
    rec = json.loads((SRC / "kareler.json").read_text())
    model, out = load(next(m[1] for m in MODELS if m[0] == name)), []
    for fr in rec["frames"]:
        img = cv2.imread(str(SRC / "drone" / f"{fr['stamp']:010.3f}.png"))
        r = model.predict(img, imgsz=IMGSZ, conf=CONF_THR, classes=[PERSON], verbose=False, device="cpu")[0]
        out.append([[*map(float, b), float(c)] for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())])
    (CACHE / f"tespit_{name}.json").write_text(json.dumps({"t0": rec["t0"], "dets": out}))
    print(f"[video] {name}: {len(out)} karede tespit tamam", flush=True)


def background(summary, shown):
    """Sabit kısım; metrik değerleri yalnızca shown içindeki (bölümü bitmiş) modeller için yazılır."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((20, HEAD // 2), "İnsan tespitinde YOLO karşılaştırması", font=FT, fill=INK, anchor="lm")
    d.text((W // 2 + 60, HEAD // 2), "Gazebo + PX4 SITL · mesafe 10 m", font=FS, fill=MUTED, anchor="mm")
    for c, (name, _, hx) in enumerate(MODELS):
        x, col = c * (COL + GAP), rgb(hx)
        d.rectangle((x, HEAD, x + COL - 1, VY - 1), fill=col)
        d.text((x + COL // 2, HEAD + NAME // 2 - 1), name, font=FN, fill=(255, 255, 255), anchor="mm")
        y0 = VY + VH + 66
        d.rounded_rectangle((x, y0, x + COL - 1, H - 46), 12, fill=CARD)
        for r, (t, key, nd, _) in enumerate(ROWS):
            y = y0 + 36 + r * 59
            if r:
                d.line((x + 24, y - 30, x + COL - 24, y - 30), fill=(54, 58, 66))
            on = name in shown
            d.text((x + 28, y), t, font=FR, fill=INK if on else MUTED, anchor="lm")
            d.text((x + COL - 28, y), tr(summary[name][key], nd) if on else "–", font=FV,
                   fill=INK if on else MUTED, anchor="rm")
    d.text((W // 2, H - 23), "Metrikler: 623 karelik test seti, güven eşiği 0,25, IoU eşiği 0,5 · "
           "Süreler CPU'da ölçülmüştür", font=FS, fill=MUTED, anchor="mm")
    return im


def final_screen(summary):
    """Kapanış: üç modelin ortalama metrikleri, sütundaki en iyi değer renkli."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((W // 2, 130), "Ortalama metrik değerleri", font=font(60, True), fill=INK, anchor="mm")
    d.text((W // 2, 205), "623 karelik test seti · güven eşiği 0,25 · IoU eşiği 0,5", font=font(28), fill=MUTED, anchor="mm")
    cx = [530 + i * 236 for i in range(len(ROWS))]
    for x, (t, *_) in zip(cx, ROWS):
        d.text((x, 320), t.replace("Süre (ms/kare)", "ms/kare"), font=font(32, True), fill=MUTED, anchor="mm")
    for r, (name, _, hx) in enumerate(MODELS):
        y, col = 450 + r * 175, rgb(hx)
        d.rounded_rectangle((60, y - 72, W - 60, y + 72), 16, fill=CARD)
        d.rectangle((60, y - 72, 74, y + 72), fill=col)
        d.text((110, y), name, font=font(48, True), fill=col, anchor="lm")
        for x, (_, key, nd, best) in zip(cx, ROWS):
            if summary[name][key] == best(summary[m[0]][key] for m in MODELS):
                d.rounded_rectangle((x - 108, y - 44, x + 108, y + 44), 12, fill=col)
            d.text((x, y), tr(summary[name][key], nd), font=font(46, True), fill=INK, anchor="mm")
    d.text((W // 2, 985), "Renkli kutu: o metrikte en iyi model · Süreler CPU'da ölçülmüştür", font=font(28), fill=MUTED, anchor="mm")
    return im


def round_trip(rec):
    """Kayıttaki gidiş (+EDGE -> -EDGE) ve dönüş (-EDGE -> +EDGE) karelerinin sıra numaraları."""
    f = 320 / math.tan(0.6)                       # 640 px genişlik, 1.2 rad görüş açısı
    ys = []
    for fr in rec["frames"]:
        g = fr["gt"][0] if fr["gt"] else None
        ys.append(-((g[0] + g[2]) / 2 - 320) / f * 9.88 if g else math.nan)
    a = next(i for i, y in enumerate(ys) if i > 80 and y <= EDGE)         # ilk uçtaki duruştan sonra
    b = next(i for i in range(a, len(ys)) if ys[i] <= -EDGE)
    c = next(i for i in range(b + 150, len(ys)) if ys[i] >= -EDGE)        # ikinci uç atlanır
    e = next(i for i in range(c, len(ys)) if ys[i] >= EDGE)
    print(f"[video] gidiş {a / rec['fps']:.2f}-{b / rec['fps']:.2f} s, dönüş {c / rec['fps']:.2f}-{e / rec['fps']:.2f} s")
    return list(range(a, b)) + list(range(c, e))


def panel(img, dets, gts, col, dim):
    """Tek sütunun kamera görüntüsü (kutularıyla)."""
    im = Image.fromarray(cv2.resize(img, (COL, VH), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    k, d = COL / img.shape[1], ImageDraw.Draw(im)
    for b, c, w in [(g, (255, 255, 255), 1) for g in gts] + [(b, col, 4) for b in dets]:
        d.rectangle([v * k for v in b[:4]], outline=c, width=w)
    for b in dets:
        txt = f"insan {tr(b[4], 2)}"
        tw = d.textlength(txt, font=FL) + 20
        label(d, min(max(0, b[0] * k), COL - tw), b[1] * k - 38, txt, col)
    return im if dim == 1 else im.point(lambda v: int(v * dim))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tespit", choices=[m[0] for m in MODELS], help="Yalnızca bu modelin tespitlerini hesapla")
    a = ap.parse_args()
    if a.tespit:
        return detect(a.tespit)
    rec = json.loads((SRC / "kareler.json").read_text())
    dets = {}
    for name, *_ in MODELS:
        c = json.loads((CACHE / f"tespit_{name}.json").read_text())
        if c["t0"] != rec["t0"] or len(c["dets"]) != len(rec["frames"]):
            raise SystemExit(f"{name} tespitleri bu kayda ait değil; önce --tespit {name} çalıştırın")
        dets[name] = c["dets"]
    summary = {r["model"]: r for r in json.loads((ROOT / "results/test_10m/metrikler.json").read_text())["summary"]}
    DST.parent.mkdir(exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(rec["fps"]), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
         "-pix_fmt", "yuv420p", "-threads", "4", "-movflags", "+faststart", str(DST)], stdin=subprocess.PIPE)
    trip, names = round_trip(rec), [m[0] for m in MODELS]

    def data(n):
        fr = rec["frames"][n]
        return cv2.imread(str(SRC / "drone" / f"{fr['stamp']:010.3f}.png")), [tuple(g) for g in fr["gt"]]

    sy = VY + VH + 33

    def still(active):
        """active sırasındaki model oynarken sabit kalan görüntü (bekleyen ve biten sütunlar)."""
        base = background(summary, names[:active])
        d = ImageDraw.Draw(base)
        for c, (n, _, hx) in enumerate(MODELS):
            x = c * (COL + GAP)
            if c == active:
                continue
            done = c < active
            img, gts = data(trip[-1] if done else trip[0])
            base.paste(panel(img, dets[n][trip[-1]] if done else [], gts if done else [], rgb(hx), 0.6 if done else 0.35), (x, VY))
            d.text((x + 24, sy), "Tamamlandı" if done else "Sırada", font=FSB, fill=MUTED, anchor="lm")
            if not done:
                d.text((x + COL // 2, VY + VH // 2), "Sırada", font=FN, fill=INK, anchor="mm")
        return base

    for active, name in enumerate(names):
        base, x, col = still(active), active * (COL + GAP), rgb(MODELS[active][2])
        for i, n in enumerate(trip):
            img, gts = data(n)
            im = base.copy()
            im.paste(panel(img, dets[name][n], gts, col, 1), (x, VY))
            d = ImageDraw.Draw(im)
            s, sc = frame_state(dets[name][n], gts)
            d.ellipse((x + 24, sy - 9, x + 42, sy + 9), fill=sc)
            d.text((x + 56, sy), s, font=FSB, fill=INK, anchor="lm")
            d.text((W - 20, HEAD // 2), f"{name} · {tr(i / rec['fps'], 1)} s / {tr(len(trip) / rec['fps'], 1)} s",
                   font=FT, fill=INK, anchor="rm")
            d.rectangle((x, VY - 6, x + COL * (i + 1) / len(trip) - 1, VY - 1), fill=INK)
            ff.stdin.write(np.asarray(im).tobytes())
    for image, sec in ((still(len(names)), DONE_S), (final_screen(summary), FINAL_S)):
        raw = np.asarray(image).tobytes()
        for _ in range(sec * rec["fps"]):
            ff.stdin.write(raw)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg hatası")
    print(f"[video] {DST}  ({len(trip) * len(names) / rec['fps'] + DONE_S + FINAL_S:.1f} s)")


if __name__ == "__main__":
    main()
