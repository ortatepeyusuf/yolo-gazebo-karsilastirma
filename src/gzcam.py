"""
Gazebo kamera köprüsü.

gz-transport üzerinden drone'un RGB kamerasını ve semantik segmentasyon kamerasının etiket
haritasını (labels_map) dinler, ikisini simülasyon zaman damgasına göre eşleştirir.
Yer gerçeği kutusu, etiket haritasındaki insan piksellerinin (label=1) sınırlarından çıkarılır.
"""
import sys
import threading
import time
from collections import OrderedDict

# Sistem Python'una kurulu gz bağlamaları (python3-gz-transport13 / python3-gz-msgs10)
for _p in ("/usr/lib/python3/dist-packages",):
    if _p not in sys.path:
        sys.path.append(_p)

import numpy as np  # noqa: E402
from gz.transport13 import Node  # noqa: E402
from gz.msgs10.image_pb2 import Image  # noqa: E402

IMAGE_TOPIC = "yolo/camera/image"
GT_TOPIC = "yolo/camera/seg/labels_map"
OBSERVER_TOPIC = "yolo/observer/image"
PERSON_LABEL = 1
MIN_MASK_PIXELS = 15   # bundan az insan pikseli -> insan yok sayılır


def _stamp(header):
    return round(header.stamp.sec + header.stamp.nsec * 1e-9, 3)


def mask_to_boxes(msg):
    """Semantik etiket haritasından insan maskesinin sıkı kutusunu çıkarır (tek insan)."""
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
    ys, xs = np.nonzero(arr[:, :, 0] == PERSON_LABEL)
    if len(xs) < MIN_MASK_PIXELS:
        return []
    return [(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))]


def image_to_bgr(msg):
    """gz.msgs.Image (RGB_INT8) -> OpenCV BGR numpy dizisi."""
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
    return arr[:, :, ::-1].copy()


class GzCamera:
    def __init__(self, image_topic=IMAGE_TOPIC, gt_topic=GT_TOPIC, maxlen=50, with_gt=True):
        self.node = Node()
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.images = OrderedDict()   # stamp -> BGR
        self.gts = OrderedDict()      # stamp -> [(x1,y1,x2,y2), ...]
        self.maxlen = maxlen
        self.last_pair_stamp = -1.0
        self.with_gt = with_gt
        if not self.node.subscribe(Image, image_topic, self._on_image):
            raise RuntimeError(f"{image_topic} aboneliği başarısız")
        if with_gt and not self.node.subscribe(Image, gt_topic, self._on_gt):
            raise RuntimeError(f"{gt_topic} aboneliği başarısız")

    def _trim(self, d):
        while len(d) > self.maxlen:
            d.popitem(last=False)

    def _on_image(self, msg):
        st = _stamp(msg.header)
        img = image_to_bgr(msg)
        with self.cond:
            self.images[st] = img
            self._trim(self.images)
            self.cond.notify_all()

    def _on_gt(self, msg):
        st = _stamp(msg.header)
        boxes = mask_to_boxes(msg)
        with self.cond:
            self.gts[st] = boxes
            self._trim(self.gts)
            self.cond.notify_all()

    def get_pair(self, timeout=5.0):
        """Aynı zaman damgalı yeni (stamp, BGR görüntü, GT kutuları) üçlüsünü bekler."""
        deadline = time.monotonic() + timeout
        with self.cond:
            while True:
                if self.with_gt:
                    common = [s for s in self.images if s in self.gts and s > self.last_pair_stamp]
                else:
                    common = [s for s in self.images if s > self.last_pair_stamp]
                if common:
                    st = max(common)
                    self.last_pair_stamp = st
                    return st, self.images[st], (self.gts[st] if self.with_gt else None)
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self.cond.wait(rem)


class GzImageGrabber:
    """Tek bir görüntü topic'inden en son kareyi alır (gözlem kamerası için)."""

    def __init__(self, topic=OBSERVER_TOPIC):
        self.node = Node()
        self.latest = None
        self.stamp = -1
        self.node.subscribe(Image, topic, self._cb)

    def _cb(self, msg):
        self.latest = image_to_bgr(msg)
        self.stamp = _stamp(msg.header)

    def wait(self, timeout=5.0, newer_than=-1):
        t = time.monotonic()
        while time.monotonic() - t < timeout:
            if self.latest is not None and self.stamp > newer_than:
                return self.latest
            time.sleep(0.02)
        return self.latest
