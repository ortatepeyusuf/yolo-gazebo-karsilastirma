"""
Tespit metrikleri (tek sınıf: person).

Tanımlar (IoU eşiği varsayılan 0.5, güven eşiği varsayılan 0.25):
  TP : bir yer gerçeği kutusuyla IoU >= eşik olacak şekilde eşleşen tespit
  FP : hiçbir yer gerçeğiyle eşleşmeyen tespit
  FN : hiçbir tespitle eşleşmeyen yer gerçeği kutusu
  TN : insanın kadrajda OLMADIĞI ve modelin de hiç tespit üretmediği kare

  Precision = TP / (TP + FP)
  Recall    = TP / (TP + FN)
  F1        = 2 * P * R / (P + R)
  Accuracy  = (TP + TN) / (TP + TN + FP + FN)
  Kare doğruluğu (frame accuracy) = doğru sınıflanan kare / toplam kare
      (doğru kare: insan varsa tüm GT'ler eşleşmiş ve FP yok; insan yoksa hiç tespit yok)

Çok küçük (kadraj kenarında yalnızca bir parçası görünen) GT kutuları "ignore" sayılır:
bunlarla örtüşen tespit FP sayılmaz, kaçırılmaları da FN sayılmaz.
"""
import numpy as np

MIN_GT_W, MIN_GT_H = 6, 20  # piksel; bundan küçük GT'ler ignore


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def split_gt(gts):
    valid, ignore = [], []
    for g in gts:
        (valid if (g[2] - g[0]) >= MIN_GT_W and (g[3] - g[1]) >= MIN_GT_H else ignore).append(g)
    return valid, ignore


def match_frame(dets, gts, iou_thr=0.5):
    """
    dets: [(x1,y1,x2,y2,score), ...]  gts: [(x1,y1,x2,y2), ...]
    Döner: her tespit için durum listesi ('tp'|'fp'|'ign'), eşleşen IoU listesi, FN sayısı.
    Tespitler skora göre azalan sırada, en iyi eşleşmemiş GT'ye açgözlü atanır (COCO tarzı).
    """
    valid, ignore = split_gt(gts)
    order = sorted(range(len(dets)), key=lambda i: -dets[i][4])
    used = [False] * len(valid)
    status = [None] * len(dets)
    ious = []
    for i in order:
        d = dets[i]
        best, bj = iou_thr, -1
        for j, g in enumerate(valid):
            if used[j]:
                continue
            v = iou(d, g)
            if v >= best:
                best, bj = v, j
        if bj >= 0:
            used[bj] = True
            status[i] = "tp"
            ious.append(best)
        elif any(iou(d, g) >= 0.1 for g in ignore):
            status[i] = "ign"
        else:
            status[i] = "fp"
    fn = used.count(False)
    return status, ious, fn, len(valid)


def evaluate(frames_dets, frames_gts, conf_thr=0.25, iou_thr=0.5):
    """Verilen güven eşiğinde toplam metrikleri hesaplar."""
    TP = FP = FN = TN = 0
    correct_frames = 0
    ious = []
    for dets, gts in zip(frames_dets, frames_gts):
        dets = [d for d in dets if d[4] >= conf_thr]
        status, fi, fn, n_valid = match_frame(dets, gts, iou_thr)
        tp, fp = status.count("tp"), status.count("fp")
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        ious += fi
        if n_valid == 0 and tp == 0 and fp == 0:
            TN += 1
            correct_frames += 1
        elif n_valid > 0 and fn == 0 and fp == 0:
            correct_frames += 1
    P = TP / (TP + FP) if TP + FP else 0.0
    R = TP / (TP + FN) if TP + FN else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    ACC = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) else 0.0
    return {
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
        "precision": P, "recall": R, "f1": F1, "accuracy": ACC,
        "frame_accuracy": correct_frames / max(1, len(frames_gts)),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
    }


def average_precision(frames_dets, frames_gts, iou_thr=0.5):
    """Tüm güven seviyeleri üzerinden AP (101 noktalı COCO enterpolasyonu) ve PR eğrisi."""
    records = []  # (score, is_tp)
    n_gt = 0
    for dets, gts in zip(frames_dets, frames_gts):
        status, _, _, n_valid = match_frame(dets, gts, iou_thr)
        n_gt += n_valid
        for d, s in zip(dets, status):
            if s != "ign":
                records.append((d[4], s == "tp"))
    if n_gt == 0:
        return 0.0, np.array([]), np.array([])
    records.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in records]) if records else np.array([0])
    fp = np.cumsum([not r[1] for r in records]) if records else np.array([0])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    # monoton azalan zarf
    env = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    rs = np.linspace(0, 1, 101)
    ap = 0.0
    for r in rs:
        idx = np.searchsorted(rec, r, side="left")
        ap += env[idx] if idx < len(env) else 0.0
    return ap / 101, rec, env


def ap50_95(frames_dets, frames_gts):
    return float(np.mean([average_precision(frames_dets, frames_gts, t)[0]
                          for t in np.arange(0.5, 0.96, 0.05)]))
