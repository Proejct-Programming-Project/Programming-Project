# Isaac 로봇을 건물 곳곳으로 teleport 해 멈춘 채 LiDAR 로 스캔하고, 정답 위치로 쌓아 PCD 지도(측위용, OSM 작성용)를 만드는 도구
"""LiDAR 로 PCD 지도 자동으로 따기.

준비: Isaac 을 LiDAR 와 함께 띄운다 (같은 ROS 도메인에 Autoware 는 끄고).
    python.sh manual_control.py --map hospital --ros2 --lidar --no-tf [--headless]
실행:
    ros2 run autoware_isaac_interface capture_pcd [--out ~/Jazzy/Autoware/maps/hospital_lidar]

순서
  1. 스캔 위치. --source-pcd (export_pcd.py 의 점유 격자 PCD) 에서 천장이 있는(= 건물 안) 바닥 칸 가운데
     벽·가구에서 --clearance 이상 떨어진 곳을 서로 --spacing 이상 떨어지게 고른다 (넓게 빈 곳부터).
     --waypoints 파일 (JSON 목록 또는 {"positions": 목록}, 항목 [x, y] 또는 [x, y, yaw deg]) 을 주면 그 위치를 그대로 쓴다
     (실외가 섞인 부지는 isaac_scenes/sitegen/site_occupancy.py 의 capture_positions.json).
  2. 위치마다 /isaac/teleport 로 옮기고 방향마다, 로봇이 완전히 멈춘 뒤 찍힌 스캔 1장을 쓴다. 방향은 --yaws 이고,
     --yaws 를 주지 않으면 파일 항목의 yaw (없으면 0·180°) 다.
     teleport 뒤 가구에 살짝 밀려도 괜찮다. 멈춘 때의 정답 위치(/isaac/odom)로 쌓는다.
  3. 장착 위치(/tf_static base_link→lidar_link)와 정답 위치로 map 좌표에 옮기고, 로봇 자기 몸(팔 포함) 점은 뺀다.
  4. --osm-voxel 칸마다 평균 낸 점으로 PCD 두 개를 저장한다. --zmax 를 주면 측위용은 그 높이까지만 남긴다 (1층만).
출력 (--out)
  pointcloud_map.pcd          측위(NDT)·SLAM 용 (--voxel 칸, x y z intensity)
  pointcloud_map_for_osm.pcd  OSM 작성용 (--osm-voxel 칸, 바닥 위 --osm-cut 까지, 바닥 z=0, 높이별 밝은 rgb)
  map_projector_info.yaml, capture_info.json, preview_osm.png
"""
import argparse
import json
import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_msgs.msg import TFMessage

from autoware_isaac_interface.pcd_io import read_pcd, write_pcd

OFF = 1 << 20  # 칸 번호를 양수로 만들어 21비트씩 묶는다 (5 cm 칸이면 ±50 km)
SELF_BOX = ((-0.55, 1.15), (-0.45, 0.45), (-0.15, 1.35))  # base_link 기준 로봇 몸 + 앞으로 뻗은 Franka [m]


def plan_waypoints(src, spacing, clearance, cell=0.1, seed=0):
    """건물 안 바닥 칸 중 장애물에서 clearance 이상 떨어진 곳을 서로 spacing 이상 떨어지게 고른다."""
    x, y, z = (src[k].astype(np.float64) for k in ("x", "y", "z"))
    x0, y0 = x.min(), y.min()
    ix, iy = ((x - x0) / cell).astype(int), ((y - y0) / cell).astype(int)
    w, h = ix.max() + 1, iy.max() + 1

    def grid(mask):
        g = np.zeros((w, h), bool)
        g[ix[mask], iy[mask]] = True
        return g

    floor = grid(np.abs(z) < 0.1)  # 점유 격자의 바닥 윗칸 (z = -0.05)
    obst = grid((z > 0.05) & (z < 1.8))  # 로봇·팔이 부딪힐 수 있는 높이
    ceil = grid((z > 2.5) & (z < 3.6))  # 천장이 있으면 건물 안

    def free_with(r_m):
        r = int(math.ceil(r_m / cell))
        pad = np.pad(obst, r)
        near = np.zeros_like(obst)
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    near |= pad[r + dx:r + dx + w, r + dy:r + dy + h]
        return floor & ceil & ~near

    rng = np.random.default_rng(seed)
    picked, bins = [], {}
    for free in (free_with(clearance * 2.0), free_with(clearance)):  # 넓게 빈 곳(복도·방 가운데)부터
        cand = np.argwhere(free)
        for i, j in cand[rng.permutation(len(cand))]:
            px, py = x0 + (i + 0.5) * cell, y0 + (j + 0.5) * cell
            bx, by = int(px // spacing), int(py // spacing)
            near = any(math.hypot(px - qx, py - qy) < spacing
                       for a in (-1, 0, 1) for b in (-1, 0, 1) for qx, qy in bins.get((bx + a, by + b), ()))
            if not near:
                picked.append((px, py))
                bins.setdefault((bx, by), []).append((px, py))
    picked.sort(key=lambda p: (round(p[1] / spacing), p[0] if round(p[1] / spacing) % 2 == 0 else -p[0]))  # 지그재그
    return picked


def load_waypoints(path, yaws):
    """--waypoints 파일 → [(x, y, [yaw deg, ...])]. yaws (--yaws) 가 있으면 모든 위치에 그 방향, 없으면 항목 yaw (없으면 0·180°)."""
    with open(os.path.expanduser(path)) as f:
        data = json.load(f)
    items = data["positions"] if isinstance(data, dict) else data
    out = []
    for it in items:
        if len(it) not in (2, 3):
            raise SystemExit(f"--waypoints 항목은 [x, y] 또는 [x, y, yaw] 여야 한다: {it}")
        out.append((float(it[0]), float(it[1]), list(yaws) if yaws else ([float(it[2])] if len(it) == 3 else [0.0, 180.0])))
    return out


def voxel_keys(p, v):
    q = np.floor(p / v).astype(np.int64) + OFF
    return q[:, 0] | (q[:, 1] << 21) | (q[:, 2] << 42)


def reduce(keys, sums, cnt):
    """같은 칸 키끼리 합친다 (sums 는 x, y, z, intensity 의 가중합, cnt 는 점 수)."""
    u, inv = np.unique(keys, return_inverse=True)
    s = np.column_stack([np.bincount(inv, weights=sums[:, c], minlength=len(u)) for c in range(sums.shape[1])])
    return u, s, np.bincount(inv, weights=cnt, minlength=len(u))


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Capture:
    def __init__(self, node):
        self.node = node
        self.cloud = None
        self.odom = None
        self.tf = None
        node.create_subscription(PointCloud2, "/isaac/points", lambda m: setattr(self, "cloud", m), 5)
        node.create_subscription(Odometry, "/isaac/odom", lambda m: setattr(self, "odom", m), 10)
        node.create_subscription(TFMessage, "/tf_static", self.on_tf,
                                 QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub = node.create_publisher(Pose, "/isaac/teleport", 1)

    def on_tf(self, m):
        for t in m.transforms:
            if t.header.frame_id == "base_link" and t.child_frame_id == "lidar_link":
                self.tf = t.transform

    def spin_until(self, cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.01)
            if cond():
                return True
        return False

    @staticmethod
    def stamp(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def scan_at(self, x, y, yaw, settle):
        """teleport → 멈출 때까지 기다림 → 그 뒤에 찍힌 스캔과 그때의 정답 위치를 돌려준다 (실패 None)."""
        p = Pose()
        p.position.x, p.position.y = x, y
        p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub.publish(p)
        t_sent = self.stamp(self.odom)

        def arrived():  # 같은 자리에서 방향만 바꿀 때도 있으므로 위치와 방향을 함께 본다
            o = self.odom.pose.pose
            th = 2.0 * math.atan2(o.orientation.z, o.orientation.w)
            dyaw = (th - yaw + math.pi) % (2.0 * math.pi) - math.pi
            return math.hypot(o.position.x - x, o.position.y - y) < 0.3 and abs(dyaw) < 0.2

        if not self.spin_until(arrived, 3.0):
            return None
        still_since = None
        end = time.monotonic() + 5.0
        while time.monotonic() < end:  # settle 초 동안 계속 멈춰 있어야 한다
            rclpy.spin_once(self.node, timeout_sec=0.01)
            tw = self.odom.twist.twist
            t = self.stamp(self.odom)
            if math.hypot(tw.linear.x, tw.linear.y) < 0.005 and abs(tw.angular.z) < 0.005 and t > t_sent:
                still_since = still_since or t
                if t - still_since >= settle:
                    break
            else:
                still_since = None
        else:
            return None
        if not self.spin_until(lambda: self.cloud is not None and self.stamp(self.cloud) >= still_since + 0.11, 3.0):
            return None  # 스캔 한 바퀴(0.1 s)가 통째로 멈춘 뒤여야 한다
        return self.cloud, self.odom


def main():
    ap = argparse.ArgumentParser(description="LiDAR 로 PCD 지도 자동으로 따기")
    ap.add_argument("--source-pcd", default=os.path.expanduser("~/Jazzy/Autoware/maps/hospital/pointcloud_map.pcd"),
                    help="스캔 위치를 고를 점유 격자 PCD (export_pcd.py 출력)")
    ap.add_argument("--out", default=os.path.expanduser("~/Jazzy/Autoware/maps/hospital_lidar"))
    ap.add_argument("--spacing", type=float, default=2.0, help="스캔 위치 사이 최소 거리 [m]")
    ap.add_argument("--clearance", type=float, default=0.6, help="장애물에서 떨어질 거리 [m]")
    ap.add_argument("--yaws", type=float, nargs="+", default=None,
                    help="위치마다 스캔할 방향 [deg] (주지 않으면 0·180°, --waypoints 항목에 yaw 가 있으면 그것)")
    ap.add_argument("--waypoints", default=None, help="스캔 위치 JSON (주면 --source-pcd 로 고르지 않는다)")
    ap.add_argument("--settle", type=float, default=0.3, help="teleport 뒤 멈춰 있어야 할 시간 [s]")
    ap.add_argument("--max-range", type=float, default=25.0, help="이보다 먼 점은 버린다 [m]")
    ap.add_argument("--voxel", type=float, default=0.1, help="측위용 PCD 칸 [m]")
    ap.add_argument("--zmax", type=float, default=None, help="측위용 PCD 에 남길 최대 높이 [m] (주지 않으면 다 남긴다)")
    ap.add_argument("--osm-voxel", type=float, default=0.05, help="OSM 작성용 PCD 칸 [m]")
    ap.add_argument("--osm-cut", type=float, default=2.0, help="OSM 작성용에 남길 바닥 위 높이 [m]")
    ap.add_argument("--limit", type=int, default=0, help="앞쪽 N 개 위치만 (시험용, 0 = 전부)")
    args, _ = ap.parse_known_args()

    if args.waypoints:
        waypoints = load_waypoints(args.waypoints, args.yaws)
    else:
        yaws = args.yaws or [0.0, 180.0]
        waypoints = [(x, y, yaws) for x, y in plan_waypoints(read_pcd(args.source_pcd), args.spacing, args.clearance)]
    if args.limit:
        waypoints = waypoints[:args.limit]
    n_scans = sum(len(w[2]) for w in waypoints)
    print(f"[capture] 스캔 위치 {len(waypoints)} 곳, 스캔 {n_scans} 장", flush=True)

    rclpy.init()
    node = rclpy.create_node("isaac_capture_pcd")
    cap = Capture(node)
    if not cap.spin_until(lambda: cap.cloud is not None and cap.odom is not None and cap.tf is not None, 30):
        raise SystemExit("/isaac/points, /isaac/odom, /tf_static(base_link→lidar_link) 를 30 s 안에 못 받았다 "
                         "(Isaac 을 --ros2 --lidar 로 띄웠는지, ROS_DOMAIN_ID 가 같은지 확인)")
    t = cap.tf
    R_bl = quat_to_R(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w)
    t_bl = np.array([t.translation.x, t.translation.y, t.translation.z])

    keys, sums, cnt = np.zeros(0, np.int64), np.zeros((0, 4)), np.zeros(0)
    batch, used, skipped, n_raw, t0 = [], 0, 0, 0, time.monotonic()
    for k, (x, y, yaws) in enumerate(waypoints):
        for yaw_deg in yaws:
            got = cap.scan_at(x, y, math.radians(yaw_deg), args.settle)
            if got is None:
                skipped += 1
                continue
            cloud, odom = got
            names = [f.name for f in cloud.fields]
            fields = ["x", "y", "z"] + (["intensity"] if "intensity" in names else [])
            a = point_cloud2.read_points_numpy(cloud, field_names=fields, skip_nans=True).astype(np.float64)
            xyz = a[:, :3]
            inten = a[:, 3] if a.shape[1] > 3 else np.zeros(len(a))
            r = np.linalg.norm(xyz, axis=1)
            pb = xyz @ R_bl.T + t_bl
            (x0, x1), (y0, y1), (z0, z1) = SELF_BOX
            own = ((pb[:, 0] > x0) & (pb[:, 0] < x1) & (pb[:, 1] > y0) & (pb[:, 1] < y1)
                   & (pb[:, 2] > z0) & (pb[:, 2] < z1))
            keep = (r > 0.3) & (r < args.max_range) & ~own
            o = odom.pose.pose
            R_mb = quat_to_R(o.orientation.x, o.orientation.y, o.orientation.z, o.orientation.w)
            pm = pb[keep] @ R_mb.T + np.array([o.position.x, o.position.y, o.position.z])
            batch.append(np.column_stack([pm, inten[keep]]))
            used += 1
            n_raw += int(keep.sum())
            if len(batch) >= 30:  # 30 장마다 5 cm 칸으로 합친다
                b = np.vstack(batch)
                keys, sums, cnt = reduce(np.concatenate([keys, voxel_keys(b[:, :3], args.osm_voxel)]),
                                         np.vstack([sums, b]), np.concatenate([cnt, np.ones(len(b))]))
                batch = []
        if (k + 1) % 20 == 0 or k + 1 == len(waypoints):
            el = time.monotonic() - t0
            print(f"[capture] {k + 1}/{len(waypoints)} 위치, 스캔 {used} 장 (건너뜀 {skipped}), "
                  f"{el:.0f} s 경과, 남은 예상 {el / (k + 1) * (len(waypoints) - k - 1):.0f} s", flush=True)
    if batch:
        b = np.vstack(batch)
        keys, sums, cnt = reduce(np.concatenate([keys, voxel_keys(b[:, :3], args.osm_voxel)]),
                                 np.vstack([sums, b]), np.concatenate([cnt, np.ones(len(b))]))
    node.destroy_node()
    rclpy.shutdown()
    if len(cnt) == 0:
        raise SystemExit("스캔을 한 장도 못 얻었다")

    fine = sums / cnt[:, None]  # osm_voxel 칸 평균 (x, y, z, intensity)
    # 측위용: voxel 칸으로 한 번 더 합친다 (점 수로 가중)
    ck, cs, cc = reduce(voxel_keys(fine[:, :3], args.voxel), fine * cnt[:, None], cnt)
    slam = cs / cc[:, None]
    n_above = 0
    if args.zmax is not None:  # 1층만: 위층·지붕·높은 나무 점을 뺀다
        n_above = int((slam[:, 2] > args.zmax).sum())
        slam = slam[slam[:, 2] <= args.zmax]
    os.makedirs(args.out, exist_ok=True)
    write_pcd(os.path.join(args.out, "pointcloud_map.pcd"), slam[:, :3], slam[:, 3])

    # OSM 작성용: 바닥 위 osm_cut 까지, 바닥 근처(±5 cm)는 z=0 으로, 높이별 밝은 색
    osm = fine[(fine[:, 2] > -0.2) & (fine[:, 2] <= args.osm_cut)].copy()
    floor = np.abs(osm[:, 2]) < 0.05
    osm[floor, 2] = 0.0
    rgb = np.zeros((len(osm), 3))
    rgb[floor] = 120
    hgt = np.clip(osm[~floor, 2] / args.osm_cut, 0, 1)[:, None]
    rgb[~floor] = (1 - hgt) * np.array([255, 220, 60]) + hgt * np.array([255, 255, 255])
    write_pcd(os.path.join(args.out, "pointcloud_map_for_osm.pcd"), osm[:, :3], osm[:, 3], rgb)

    with open(os.path.join(args.out, "map_projector_info.yaml"), "w") as f:
        f.write("projector_type: Local\n")
    info = {"source_pcd": None if args.waypoints else args.source_pcd, "waypoints_file": args.waypoints,
            "waypoints": len(waypoints), "yaws_deg": args.yaws or ("file" if args.waypoints else [0.0, 180.0]),
            "scans_used": used, "scans_skipped": skipped, "raw_points": n_raw,
            "voxel_m": args.voxel, "zmax_m": args.zmax, "points_above_zmax_removed": n_above,
            "osm_voxel_m": args.osm_voxel, "osm_cut_m": args.osm_cut,
            "points_slam": int(len(slam)), "points_osm": int(len(osm)), "points_osm_floor": int(floor.sum()),
            "intensity_range": [float(fine[:, 3].min()), float(fine[:, 3].max())],
            "wall_time_s": round(time.monotonic() - t0, 1)}
    with open(os.path.join(args.out, "capture_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    try:  # 위에서 본 미리보기 (회색 바닥, 노랑→흰색 벽·가구)
        from PIL import Image

        c = 0.05
        xmin, ymax = osm[:, 0].min(), osm[:, 1].max()
        ix = ((osm[:, 0] - xmin) / c).astype(int)
        iy = ((ymax - osm[:, 1]) / c).astype(int)
        img = np.zeros((iy.max() + 1, ix.max() + 1, 3), np.uint8)
        order = np.argsort(osm[:, 2])  # 높은 점이 위에 그려지게
        img[iy[order], ix[order]] = rgb[order].astype(np.uint8)
        Image.fromarray(img).save(os.path.join(args.out, "preview_osm.png"))
    except Exception as e:  # noqa: BLE001 미리보기는 없어도 된다
        print(f"[capture] 미리보기 생략: {e}", flush=True)
    for key, v in info.items():
        print(f"[capture] {key} = {v}", flush=True)
    print(f"[capture] 저장 {args.out}", flush=True)


if __name__ == "__main__":
    main()
