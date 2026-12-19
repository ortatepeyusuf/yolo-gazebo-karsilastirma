"""Karşılaştırılan modeller (hepsi nano, COCO ön-eğitimli, sınıf 0 = person)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"

MODELS = [
    # (görünen ad, ağırlık dosyası, grafik rengi)
    ("YOLOv8n", "yolov8n.pt", "#2a78d6"),
    ("YOLO11n", "yolo11n.pt", "#eb6834"),
    ("YOLO26n", "yolo26n.pt", "#1baf7a"),
]

IMGSZ = 640
CONF_THR = 0.25   # Ultralytics varsayılan çalışma eşiği
IOU_THR = 0.5     # TP için IoU eşiği
PERSON = 0


def load(weights_name):
    """Ağırlığı weights/ altında tutar; yoksa Ultralytics'ten indirir."""
    import os
    from ultralytics import YOLO
    WEIGHTS.mkdir(exist_ok=True)
    cwd = os.getcwd()
    os.chdir(WEIGHTS)            # otomatik indirme weights/ içine yapılsın
    try:
        model = YOLO(weights_name)
    finally:
        os.chdir(cwd)
    return model
