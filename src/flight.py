#!/usr/bin/env python3
"""
PX4 SITL uçuş kontrolü (pymavlink, OFFBOARD modu).

Drone'u kalkış noktasında ALT metreye kaldırır, burnunu Gazebo +X yönüne (insana) çevirir ve
konumu sabit tutar. Test boyunca arka planda çalışır; drone hedef irtifaya ulaşınca
logs/flight_ready dosyasını oluşturur. Ctrl+C / SIGTERM ile iniş yapıp çıkar.

Koordinatlar: PX4 yerel çerçevesi NED (x=Kuzey=Gazebo +Y, y=Doğu=Gazebo +X).
Gazebo +X'e bakmak için NED yaw = +pi/2.
"""
import argparse
import math
import signal
import sys
import threading
import time
import functools

print = functools.partial(print, flush=True)  # noqa: A001
from pathlib import Path

from pymavlink import mavutil

ROOT = Path(__file__).resolve().parents[1]
READY_FLAG = ROOT / "logs" / "flight_ready"

PX4_MODE_OFFBOARD = 6
PX4_MODE_AUTO = 4
PX4_SUB_LAND = 6
TYPE_MASK_POS_YAW = 0b0000_1001_1111_1000  # yalnızca x,y,z ve yaw kullanılır


class Flight:
    def __init__(self, url, alt, yaw):
        self.alt, self.yaw = alt, yaw
        print(f"[flight] MAVLink bağlantısı: {url}")
        self.m = mavutil.mavlink_connection(url, source_system=245)
        self.m.wait_heartbeat(timeout=60)
        print(f"[flight] heartbeat alındı (sys={self.m.target_system})")
        self.running = True
        self.sp = (0.0, 0.0, -alt, yaw)
        self.z = 0.0
        self.t0 = time.monotonic()

    # --- yardımcılar -------------------------------------------------------
    def set_param(self, name, value, ptype=mavutil.mavlink.MAV_PARAM_TYPE_INT32):
        self.m.mav.param_set_send(self.m.target_system, self.m.target_component,
                                  name.encode(), float(value), ptype)
        time.sleep(0.05)

    def cmd(self, command, *p):
        p = list(p) + [0] * (7 - len(p))
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     command, 0, *p)

    def set_mode(self, main, sub=0):
        self.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE,
                 mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, main, sub)

    def stream_setpoints(self):
        while self.running:
            x, y, z, yaw = self.sp
            self.m.mav.set_position_target_local_ned_send(
                int((time.monotonic() - self.t0) * 1000), self.m.target_system,
                self.m.target_component, mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                TYPE_MASK_POS_YAW, x, y, z, 0, 0, 0, 0, 0, 0, yaw, 0)
            time.sleep(0.05)  # 20 Hz

    def read_loop(self):
        while self.running:
            msg = self.m.recv_match(type=["LOCAL_POSITION_NED", "STATUSTEXT"], blocking=True, timeout=1)
            if msg is None:
                continue
            if msg.get_type() == "LOCAL_POSITION_NED":
                self.z = msg.z
            elif msg.get_type() == "STATUSTEXT":
                print(f"[px4] {msg.text}")

    def armed(self):
        hb = self.m.recv_match(type="HEARTBEAT", blocking=True, timeout=2)
        return bool(hb and hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)

    # --- akış --------------------------------------------------------------
    def run(self):
        # GCS/RC olmadan SITL'de uçabilmek için failsafe ayarları
        for name, val in (("NAV_RCL_ACT", 0), ("NAV_DLL_ACT", 0), ("COM_RCL_EXCEPT", 4)):
            self.set_param(name, val)
        for name, val in (("COM_OF_LOSS_T", 5.0), ("COM_DISARM_PRFLT", 60.0)):
            self.set_param(name, val, mavutil.mavlink.MAV_PARAM_TYPE_REAL32)

        threading.Thread(target=self.stream_setpoints, daemon=True).start()
        time.sleep(1.5)

        # EKF hazır olana kadar OFFBOARD + ARM denemesi
        for attempt in range(60):
            self.set_mode(PX4_MODE_OFFBOARD)
            time.sleep(0.3)
            self.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            time.sleep(1.0)
            if self.armed():
                print(f"[flight] ARM edildi ({attempt + 1}. deneme), OFFBOARD kalkış -> {self.alt} m")
                break
        else:
            print("[flight] ARM başarısız!")
            return 1

        threading.Thread(target=self.read_loop, daemon=True).start()
        t = time.monotonic()
        while abs(-self.z - self.alt) > 0.15 and time.monotonic() - t < 40:
            time.sleep(0.2)
        time.sleep(3)  # salınımın sönmesi
        self.trim_yaw()
        READY_FLAG.parent.mkdir(exist_ok=True)
        READY_FLAG.write_text(f"alt={-self.z:.2f}\n")
        print(f"[flight] Hedef irtifada sabit (z={-self.z:.2f} m). Test için hazır.")

        while self.running:
            time.sleep(0.5)
        return 0

    def trim_yaw(self, world="yolo_test", model="x500_yolo_0"):
        """
        PX4'ün manyetik sapma modeli ile Gazebo manyetik alanı arasındaki küçük farktan doğan
        yön hatasını giderir: Gazebo'daki gerçek yaw okunur ve NED yaw setpoint'i düzeltilir,
        böylece kamera insanın yürüdüğü hatta tam dik bakar.
        """
        try:
            from gz.transport13 import Node
            from gz.msgs10.pose_v_pb2 import Pose_V
        except ImportError:
            print("[flight] gz python bağlamaları yok, yaw düzeltmesi atlandı")
            return
        state = {}

        def cb(msg):
            for p in msg.pose:
                if p.name == model:
                    q = p.orientation
                    state["yaw"] = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))

        node = Node()
        node.subscribe(Pose_V, f"/world/{world}/pose/info", cb)
        for _ in range(4):
            state.clear()
            t = time.monotonic()
            while "yaw" not in state and time.monotonic() - t < 3:
                time.sleep(0.05)
            if "yaw" not in state:
                break
            err = state["yaw"]  # Gazebo'da hedef yaw = 0 (+X)
            print(f"[flight] Gazebo yaw hatası: {math.degrees(err):+.2f}°")
            if abs(err) < math.radians(0.5):
                break
            x, y, z, yaw = self.sp
            self.sp = (x, y, z, yaw + err)   # Gazebo CCW(+) <-> NED CW(+)
            time.sleep(3)
        node.unsubscribe(f"/world/{world}/pose/info")

    def land(self, *_):
        print("[flight] İniş...")
        READY_FLAG.unlink(missing_ok=True)
        self.set_mode(PX4_MODE_AUTO, PX4_SUB_LAND)
        time.sleep(0.5)
        self.running = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="udpin:0.0.0.0:14540")
    ap.add_argument("--alt", type=float, default=2.0, help="Askı irtifası (m)")
    ap.add_argument("--yaw", type=float, default=math.pi / 2, help="NED yaw (rad); pi/2 = Gazebo +X")
    a = ap.parse_args()
    READY_FLAG.unlink(missing_ok=True)
    f = Flight(a.url, a.alt, a.yaw)
    signal.signal(signal.SIGTERM, f.land)
    signal.signal(signal.SIGINT, f.land)
    sys.exit(f.run())


if __name__ == "__main__":
    main()
