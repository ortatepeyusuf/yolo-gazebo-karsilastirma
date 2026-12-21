#!/usr/bin/env python3
"""
Test dünyasını (worlds/yolo_test.sdf) üretir.

Senaryo
-------
* Drone (x500_yolo) orijinde, +X yönüne bakarak ALT metrede askıda kalır.
* İnsan (Gazebo actor) drone'dan SABİT X = DIST metre uzaklıkta, yalnızca Y ekseninde
  (yatay / sağa-sola) yürür ve uç noktalarda DURUR.
    0 -> +A (dur) -> -A (dur) -> +B (dur, görüş alanı dışı) -> -B (dur, görüş alanı dışı) -> 0
  A: görüş alanı içinde kalan genlik, B: kişinin kadrajdan çıktığı geniş genlik.
  Kadraj dışı anlar "insan yok" (negatif) kareleri üretir; böylece accuracy (TN dahil) anlamlı olur.
* Yanlış pozitif (FP) üretebilecek dikkat dağıtıcı nesneler (kutular, direk, ağaç benzeri cisim).

Kullanım:  python3 src/gen_world.py --dist 10 --amp 5 --wide 8.5
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTOR_URI = "https://fuel.gazebosim.org/1.0/Mingfei/models/actor/tip/files/meshes/walk.dae"


def build_trajectory(dist, amp, wide, speed, pause, turn):
    """(t, x, y, yaw) waypoint listesi döndürür. yaw=+pi/2 -> +Y yönüne yürüyüş."""
    wps = []
    t = 0.0
    y = 0.0
    yaw = math.pi / 2
    wps.append((t, dist, y, yaw))
    for target in (amp, -amp, wide, -wide, 0.0):
        direction = math.copysign(1.0, target - y)
        new_yaw = math.pi / 2 if direction > 0 else -math.pi / 2
        if abs(new_yaw - yaw) > 1e-6:          # yerinde dönüş
            t += turn
            wps.append((t, dist, y, new_yaw))
            yaw = new_yaw
        t += abs(target - y) / speed           # yürüyüş
        y = target
        wps.append((t, dist, y, yaw))
        if target != 0.0:                       # uçta bekleme (durma)
            t += pause
            wps.append((t, dist, y, yaw))
    # Döngü başına dönerken yönü başlangıçtaki gibi +Y'ye çevir
    if abs(yaw - math.pi / 2) > 1e-6:
        t += turn
        wps.append((t, dist, y, math.pi / 2))
    return wps


def densify(wps, step):
    """Anahtar waypoint'leri `step` saniye aralıklı doğrusal örneklere böler.

    Gazebo actor yörüngesini waypoint'ler arasında spline ile ara değerler. Seyrek noktalarda bu
    spline duruşlarda insanı ~0,8 m kaydırıyor (aynı konumdaki iki nokta arasında bile komşu
    noktalardan gelen teğet yüzünden ileri gidip geri geliyor). Sık ve doğrusal dizilmiş noktalarda
    spline düz çizgiye oturur; duruşta komşu noktalar aynı olduğundan insan yerinde kalır.
    Dönüşler, insanın yüzü kameraya (yaw = pi) bakacak yönde yapılır.
    """
    out = [wps[0]]
    for (t0, x0, y0, a0), (t1, x1, y1, a1) in zip(wps, wps[1:]):
        if a1 - a0 < -1e-6:            # +pi/2 -> -pi/2: pi üzerinden (kameraya dönük) dön
            a1 += 2 * math.pi
        n = max(1, math.ceil((t1 - t0) / step - 1e-9))
        for k in range(1, n + 1):
            r = k / n
            a = a0 + r * (a1 - a0)
            a = math.atan2(math.sin(a), math.cos(a))
            out.append((t0 + r * (t1 - t0), x0 + r * (x1 - x0), y0 + r * (y1 - y0), a))
    return out


def box(name, pose, size, rgb):
    r, g, b = rgb
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{pose}</pose>
      <link name="link">
        <visual name="v"><geometry><box><size>{size}</size></box></geometry>
          <material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material></visual>
        <collision name="c"><geometry><box><size>{size}</size></box></geometry></collision>
      </link>
    </model>"""


def cylinder(name, pose, radius, length, rgb):
    r, g, b = rgb
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{pose}</pose>
      <link name="link">
        <visual name="v"><geometry><cylinder><radius>{radius}</radius><length>{length}</length></cylinder></geometry>
          <material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material></visual>
        <collision name="c"><geometry><cylinder><radius>{radius}</radius><length>{length}</length></cylinder></geometry></collision>
      </link>
    </model>"""


def tree(name, x, y):
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{x} {y} 0 0 0 0</pose>
      <link name="link">
        <visual name="trunk"><pose>0 0 1.0 0 0 0</pose>
          <geometry><cylinder><radius>0.15</radius><length>2.0</length></cylinder></geometry>
          <material><ambient>0.4 0.25 0.1 1</ambient><diffuse>0.4 0.25 0.1 1</diffuse></material></visual>
        <visual name="crown"><pose>0 0 2.6 0 0 0</pose>
          <geometry><sphere><radius>1.0</radius></sphere></geometry>
          <material><ambient>0.1 0.5 0.15 1</ambient><diffuse>0.1 0.5 0.15 1</diffuse></material></visual>
      </link>
    </model>"""


def make_world(args):
    wps = build_trajectory(args.dist, args.amp, args.wide, args.speed, args.pause, args.turn)
    wp_xml = "\n".join(
        f"          <waypoint><time>{t:.2f}</time><pose>{x:.3f} {y:.3f} 1.0 0 0 {yaw:.4f}</pose></waypoint>"
        for (t, x, y, yaw) in densify(wps, args.step)
    )
    d = args.dist
    distractors = "".join([
        box("kutu_kirmizi", f"{d + 6} -6 0.5 0 0 0.4", "1 1 1", (0.8, 0.1, 0.1)),
        box("kutu_mavi", f"{d + 8} 4 0.75 0 0 0", "1.5 1.5 1.5", (0.1, 0.2, 0.8)),
        box("kutu_sari_dar", f"{d + 4} 1.5 0.9 0 0 0", "0.45 0.35 1.8", (0.85, 0.75, 0.2)),
        cylinder("direk", f"{d + 3} -3 1.0 0 0 0", 0.12, 2.0, (0.3, 0.3, 0.3)),
        tree("agac_1", d + 10, -2),
        tree("agac_2", d + 12, 7),
        box("duvar", f"{d + 20} 0 2 0 0 0", "0.5 40 4", (0.65, 0.6, 0.55)),
    ])

    world = f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- OTOMATİK ÜRETİLDİ: src/gen_world.py --dist {args.dist} --amp {args.amp} --wide {args.wide} -->
<sdf version="1.9">
  <world name="yolo_test">
    <physics type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <scene>
      <grid>false</grid>
      <ambient>0.5 0.5 0.5 1</ambient>
      <background>0.62 0.78 0.95 1</background>
      <shadows>true</shadows>
    </scene>

    <light name="sun" type="directional">
      <pose>0 0 100 0 0 0</pose>
      <cast_shadows>true</cast_shadows>
      <intensity>1</intensity>
      <direction>-0.4 0.3 -0.85</direction>
      <diffuse>0.95 0.95 0.95 1</diffuse>
      <specular>0.3 0.3 0.3 1</specular>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>1 1</size></plane></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>500 500</size></plane></geometry>
          <material>
            <ambient>0.42 0.55 0.35 1</ambient>
            <diffuse>0.42 0.55 0.35 1</diffuse>
            <specular>0.05 0.05 0.05 1</specular>
          </material>
        </visual>
      </link>
    </model>

    <!-- Yürüyüş hattını belirten zemin şeridi (yalnızca görsel) -->
    <model name="yurume_seridi">
      <static>true</static>
      <pose>{d} 0 0.005 0 0 0</pose>
      <link name="link">
        <visual name="v"><geometry><box><size>1.2 {2 * args.wide + 3} 0.01</size></box></geometry>
          <material><ambient>0.55 0.5 0.45 1</ambient><diffuse>0.55 0.5 0.45 1</diffuse></material></visual>
      </link>
    </model>

    <!-- TEST HEDEFİ: drone'dan sabit {d} m uzaklıkta sağa-sola yürüyüp duran insan -->
    <actor name="insan">
      <skin>
        <filename>{ACTOR_URI}</filename>
        <scale>1.0</scale>
      </skin>
      <animation name="walk">
        <filename>{ACTOR_URI}</filename>
        <interpolate_x>true</interpolate_x>
      </animation>
      <script>
        <loop>true</loop>
        <delay_start>0</delay_start>
        <auto_start>true</auto_start>
        <trajectory id="0" type="walk" tension="0.0">
{wp_xml}
        </trajectory>
      </script>
      <!-- Segmentasyon kamerası için semantik etiket: 1 = person -->
      <plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">
        <label>1</label>
      </plugin>
    </actor>
{distractors}

    <!-- PX4 SITL'in bağlanacağı drone (PX4_GZ_MODEL_NAME=x500_yolo_0) -->
    <include>
      <uri>model://x500_yolo</uri>
      <name>x500_yolo_0</name>
      <pose>0 0 0.25 0 0 0</pose>
    </include>

    <!-- Rapor görselleri için sahneyi yandan-yukarıdan gören sabit gözlem kamerası -->
    <model name="gozlem_kamerasi">
      <static>true</static>
      <pose>-7 -3 5.5 0 0.30 0.197</pose>
      <link name="link">
        <sensor name="gozlem" type="camera">
          <topic>yolo/observer/image</topic>
          <always_on>true</always_on>
          <update_rate>2</update_rate>
          <camera>
            <horizontal_fov>1.15</horizontal_fov>
            <image><width>960</width><height>540</height></image>
            <clip><near>0.1</near><far>300</far></clip>
          </camera>
        </sensor>
      </link>
    </model>

    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971057728974</latitude_deg>
      <longitude_deg>8.546163739800146</longitude_deg>
      <elevation>0</elevation>
    </spherical_coordinates>
  </world>
</sdf>
"""
    out = ROOT / "worlds" / "yolo_test.sdf"
    out.write_text(world, encoding="utf-8")
    meta = {
        "dist_m": args.dist, "amp_m": args.amp, "wide_m": args.wide,
        "speed_mps": args.speed, "pause_s": args.pause, "turn_s": args.turn, "step_s": args.step,
        "cycle_s": wps[-1][0], "waypoints": wps,
    }
    (ROOT / "worlds" / "yolo_test_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[gen_world] {out} yazıldı. Döngü süresi: {wps[-1][0]:.1f} s, {len(wps)} waypoint")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dist", type=float, default=10.0, help="İnsan-drone sabit uzaklığı (m)")
    p.add_argument("--amp", type=float, default=5.0, help="Kadraj içi yatay genlik (m)")
    p.add_argument("--wide", type=float, default=8.5, help="Kadraj dışına çıkılan genlik (m)")
    p.add_argument("--speed", type=float, default=1.1, help="Yürüme hızı (m/s)")
    p.add_argument("--pause", type=float, default=2.5, help="Uçlarda durma süresi (s)")
    p.add_argument("--turn", type=float, default=0.8, help="Yerinde dönüş süresi (s)")
    p.add_argument("--step", type=float, default=0.1,
                   help="SDF'e yazılan waypoint aralığı (s); seyrek olursa insan duruşta kayar")
    make_world(p.parse_args())
