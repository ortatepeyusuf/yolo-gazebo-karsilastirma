#!/usr/bin/env python3
"""
Kaydedilen simülasyon veri seti üzerinde YOLOv8n / YOLO11n / YOLO26n karşılaştırması.

Her model aynı karelerle çalıştırılır; tespitler (person sınıfı, conf >= 0.001) saklanır,
ardından seçilen çalışma eşiğinde Precision / Recall / F1 / Accuracy, ayrıca AP50,
AP50-95, ortalama IoU ve çıkarım süresi hesaplanır. Sonuçlar results/<veri_seti>/ altına yazılır.

Kullanım: python src/evaluate.py --data data/test_10m
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

import metrics as M
from models_cfg import CONF_THR, IMGSZ, IOU_THR, MODELS, PERSON, ROOT, load

PHASES = ["yuruyor", "duruyor", "donuyor"]


def run_model(model, frames, data_dir):
    """Tüm karelerde çıkarım; (tespitler, süreler_ms) döndürür."""
    first = cv2.imread(str(data_dir / frames[0]["file"]))
    for _ in range(5):  # ısınma
        model.predict(first, imgsz=IMGSZ, conf=0.001, classes=[PERSON], verbose=False, device="cpu")
    all_dets, times = [], []
    for i, fr in enumerate(frames):
        img = cv2.imread(str(data_dir / fr["file"]))
        t0 = time.perf_counter()
        r = model.predict(img, imgsz=IMGSZ, conf=0.001, classes=[PERSON], verbose=False, device="cpu")[0]
        times.append((time.perf_counter() - t0) * 1000)
        b = r.boxes
        dets = [(*map(float, xyxy), float(c)) for xyxy, c in zip(b.xyxy.tolist(), b.conf.tolist())]
        all_dets.append(dets)
        if (i + 1) % 100 == 0:
            print(f"    {i + 1}/{len(frames)} kare, ort. {np.mean(times):.1f} ms")
    return all_dets, times


def plot_all(res_dir, summary, curves, sweeps, phase_tab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    })
    names = [s["model"] for s in summary]
    colors = {n: c for n, _, c in MODELS}

    # 1) Ana metrikler (gruplu çubuk)
    keys = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"), ("accuracy", "Accuracy")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.26
    x = np.arange(len(keys))
    for i, s in enumerate(summary):
        vals = [s[k] for k, _ in keys]
        bars = ax.bar(x + (i - 1) * w, vals, w - 0.03, color=colors[s["model"]], label=s["model"])
        for bx, v in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, [l for _, l in keys])
    lo = min(min(s[k] for k, _ in keys) for s in summary)
    ax.set_ylim(max(0, lo - 0.1), 1.03)
    ax.set_title(f"Tespit metrikleri (conf ≥ {CONF_THR}, IoU ≥ {IOU_THR})", color=INK, loc="left")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    ax.grid(axis="x", visible=False)
    fig.savefig(res_dir / "metrikler.png")
    plt.close(fig)

    # 2) PR eğrileri
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for s in summary:
        rec, prec = curves[s["model"]]
        ax.plot(rec, prec, lw=2, color=colors[s["model"]], label=f"{s['model']}  AP50={s['ap50']:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision–Recall eğrisi (IoU ≥ 0.5)", color=INK, loc="left")
    ax.legend(loc="lower left")
    fig.savefig(res_dir / "pr_egrisi.png")
    plt.close(fig)

    # 3) Güven eşiğine göre F1 / Precision / Recall (küçük çoklu)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (k, lbl) in zip(axes, [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]):
        for n in names:
            th, rows = sweeps[n]
            ax.plot(th, [r[k] for r in rows], lw=2, color=colors[n], label=n)
        ax.axvline(CONF_THR, color=INK2, lw=1, ls="--")
        ax.set_title(lbl, color=INK, loc="left")
        ax.set_xlabel("Güven eşiği")
    axes[0].legend(loc="lower left")
    fig.savefig(res_dir / "esik_taramasi.png")
    plt.close(fig)

    # 4) Çıkarım süresi
    fig, ax = plt.subplots(figsize=(6, 3))
    vals = [s["latency_ms_mean"] for s in summary]
    bars = ax.barh(names, vals, 0.55, color=[colors[n] for n in names])
    for b, s in zip(bars, summary):
        ax.text(b.get_width() + 0.5, b.get_y() + b.get_height() / 2,
                f"{s['latency_ms_mean']:.1f} ms  ({s['fps']:.1f} FPS)", va="center", fontsize=8.5, color=INK2)
    ax.set_xlabel("Kare başına ortalama süre (ms, CPU)")
    ax.set_xlim(0, max(vals) * 1.45)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("Çıkarım süresi", color=INK, loc="left")
    fig.savefig(res_dir / "cikarim_suresi.png")
    plt.close(fig)

    # 5) Faz bazında F1 (yürürken / dururken / dönerken)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(PHASES))
    for i, n in enumerate(names):
        vals = [phase_tab[n][p]["f1"] for p in PHASES]
        bars = ax.bar(x + (i - 1) * w, vals, w - 0.03, color=colors[n], label=n)
        for bx, v in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, ["Yürürken", "Dururken", "Dönerken"])
    lo = min(phase_tab[n][p]["f1"] for n in names for p in PHASES)
    ax.set_ylim(max(0, lo - 0.1), 1.03)
    ax.set_title("İnsanın hareket fazına göre F1-score", color=INK, loc="left")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    ax.grid(axis="x", visible=False)
    fig.savefig(res_dir / "faz_f1.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "test_10m"))
    a = ap.parse_args()
    data_dir = Path(a.data).resolve()
    ann = json.loads((data_dir / "annotations.json").read_text())
    frames = ann["frames"]
    gts = [[tuple(g) for g in fr["gt"]] for fr in frames]
    res_dir = ROOT / "results" / data_dir.name
    res_dir.mkdir(parents=True, exist_ok=True)
    n_pos = sum(1 for g in gts if M.split_gt(g)[0])
    print(f"[eval] {len(frames)} kare ({n_pos} insan içeren, {len(frames) - n_pos} insansız)")

    summary, curves, sweeps, phase_tab = [], {}, {}, {}
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    for name, weights, _ in MODELS:
        print(f"[eval] {name} ({weights})")
        model = load(weights)
        dets, times = run_model(model, frames, data_dir)
        m = M.evaluate(dets, gts, CONF_THR, IOU_THR)
        ap50, rec, prec = M.average_precision(dets, gts, 0.5)
        m.update({
            "model": name, "weights": weights, "ap50": ap50, "ap50_95": M.ap50_95(dets, gts),
            "latency_ms_mean": float(np.mean(times)), "latency_ms_std": float(np.std(times)),
            "fps": 1000.0 / float(np.mean(times)),
            "params_M": sum(p.numel() for p in model.model.parameters()) / 1e6,
        })
        summary.append(m)
        curves[name] = (rec, prec)
        sweeps[name] = (thresholds, [M.evaluate(dets, gts, t, IOU_THR) for t in thresholds])
        phase_tab[name] = {}
        for p in PHASES:
            idx = [i for i, fr in enumerate(frames) if fr["phase"] == p]
            phase_tab[name][p] = M.evaluate([dets[i] for i in idx], [gts[i] for i in idx], CONF_THR, IOU_THR)
            phase_tab[name][p]["n_frames"] = len(idx)
        # Kare bazında ayrıntı
        with open(res_dir / f"kareler_{name}.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["stamp", "phase", "actor_y", "n_gt", "n_det", "tp", "fp", "fn", "best_conf", "ms"])
            for fr, d, g, t in zip(frames, dets, gts, times):
                dd = [x for x in d if x[4] >= CONF_THR]
                st, _, fn, nv = M.match_frame(dd, g, IOU_THR)
                wr.writerow([fr["stamp"], fr["phase"], fr["actor_y"], nv, len(dd), st.count("tp"),
                             st.count("fp"), fn, f"{max([x[4] for x in d], default=0):.3f}", f"{t:.1f}"])
        print(f"    P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
              f"Acc={m['accuracy']:.4f} AP50={ap50:.4f} {m['latency_ms_mean']:.1f} ms")

    # Tablolar
    cols = ["model", "precision", "recall", "f1", "accuracy", "frame_accuracy", "ap50", "ap50_95",
            "mean_iou", "TP", "FP", "FN", "TN", "latency_ms_mean", "fps", "params_M"]
    with open(res_dir / "metrikler.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for s in summary:
            wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    out = {"dataset": data_dir.name, "n_frames": len(frames), "n_positive_frames": n_pos,
           "conf_thr": CONF_THR, "iou_thr": IOU_THR, "world": ann["world"],
           "summary": summary, "per_phase": phase_tab}
    (res_dir / "metrikler.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    lines = ["| Model | Precision | Recall | F1 | Accuracy | AP50 | AP50-95 | Ort. IoU | TP | FP | FN | TN | ms/kare | FPS |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['model']} | {s['precision']:.4f} | {s['recall']:.4f} | {s['f1']:.4f} | "
                     f"{s['accuracy']:.4f} | {s['ap50']:.4f} | {s['ap50_95']:.4f} | {s['mean_iou']:.3f} | "
                     f"{s['TP']} | {s['FP']} | {s['FN']} | {s['TN']} | {s['latency_ms_mean']:.1f} | {s['fps']:.1f} |")
    lines += ["", "Faz bazında (conf ≥ %.2f):" % CONF_THR, "",
              "| Model | Faz | Kare | Precision | Recall | F1 | Accuracy |", "|---|---|---|---|---|---|---|"]
    for n in phase_tab:
        for p in PHASES:
            r = phase_tab[n][p]
            lines.append(f"| {n} | {p} | {r['n_frames']} | {r['precision']:.4f} | {r['recall']:.4f} | "
                         f"{r['f1']:.4f} | {r['accuracy']:.4f} |")
    (res_dir / "metrikler.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    plot_all(res_dir, summary, curves, sweeps, phase_tab)
    print(f"\n[eval] Sonuçlar: {res_dir}")


if __name__ == "__main__":
    main()
