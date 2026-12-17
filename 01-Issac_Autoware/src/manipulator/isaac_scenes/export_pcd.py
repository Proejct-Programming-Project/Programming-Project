# Isaac 장면의 충돌 형상을 3D 점유 격자로 떠서 Autoware 지도용 PCD 두 개(측위·SLAM 용, OSM 작성용 바닥 보정)로 저장하는 스크립트
"""Isaac 장면 → PCD (Isaac Occupancy Map 확장의 generate3d 사용).

실행 (Isaac Sim 설치 폴더의 python.sh):
    ~/Jazzy/Isaac/IsaacSim_6.1.0/python.sh export_pcd.py --map hospital

출력 (--out, 기본 ~/Jazzy/Autoware/maps/<map>):
    pointcloud_map.pcd          측위(NDT)·SLAM 용. Isaac world 좌표 그대로 (= Autoware map 좌표), 바닥 윗칸부터 천장·지붕까지.
                                바닥 아래의 꽉 찬 지반(병원은 약 4 m 두께)은 LiDAR 가 볼 수 없으므로 뺀다
    pointcloud_map_for_osm.pcd  lanelet2(OSM) 작성용. 바닥 윗면을 z=0 으로 맞추고, 바닥 위 --osm-cut [m] 보다 높은 것(천장·지붕)은 뺐다
    map_projector_info.yaml     projector_type: Local (map 좌표 = Isaac world 좌표)
    export_pcd_info.json        격자 크기·범위·바닥 높이·점 개수
    preview_osm.png             OSM 작성용 PCD 를 위에서 본 그림 (회색 = 바닥, 진할수록 높음)
점은 충돌 형상이 차지한 격자 칸의 중심이다 (실제 LiDAR 처럼 보이는 면만이 아니라 벽 두께 전체).
"""
import argparse
import json
import os
import time

MAPS = {  # manual_control.py 와 같은 맵 (바닥 평면은 넣지 않는다. 맵 자체 바닥만 뜬다)
    "grid": "Isaac/Environments/Grid/default_environment.usd",
    "simple_room": "Isaac/Environments/Simple_Room/simple_room.usd",
    "office": "Isaac/Environments/Office/office.usd",
    "hospital": "Isaac/Environments/Hospital/hospital.usd",
    "warehouse": "Isaac/Environments/Simple_Warehouse/warehouse.usd",
}
parser = argparse.ArgumentParser(description="Isaac 장면 → Autoware PCD (측위용 + OSM 작성용)")
parser.add_argument("--map", choices=MAPS, default="hospital")
parser.add_argument("--out", default=None, help="출력 폴더 (기본 ~/Jazzy/Autoware/maps/<map>)")
parser.add_argument("--cell", type=float, default=0.1, help="격자 크기 [m] (0.05 는 칸이 8배라 느리고 크다)")
parser.add_argument("--osm-cut", type=float, default=2.0, help="OSM 작성용 PCD 에 남길 바닥 위 높이 [m] (천장·지붕 제거)")
args, _ = parser.parse_known_args()
out_dir = os.path.expanduser(args.out or f"~/Jazzy/Autoware/maps/{args.map}")

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.physx  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.storage.native import get_assets_root_path, path_join  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

app_utils.enable_extension("isaacsim.asset.gen.omap")
simulation_app.update()
from isaacsim.asset.gen.omap.bindings import _omap  # noqa: E402


def write_pcd(path, xyz, height):
    """PCL 이 읽는 binary PCD (x y z intensity float32, Autoware 샘플 지도와 같은 형식).

    intensity 는 바닥 위 높이로 만든다 (바닥 80, 그 위 120 → 255). Vector Map Builder 는 점을 intensity 로
    칠하는데, intensity 가 없으면 검은 배경에 검은 점이 되어 아무것도 안 보였다 (2026-10-19).
    """
    inten = np.where(height <= 0.0, 80.0, 120.0 + 135.0 * np.clip(height / 3.0, 0.0, 1.0))
    data = np.ascontiguousarray(np.column_stack([xyz, inten]), dtype="<f4")
    n = len(data)
    header = ("# .PCD v0.7 - exported from Isaac Sim occupancy map (export_pcd.py)\n"
              "VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
              f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


# --- 맵 불러오기 (manual_control.py 와 같은 좌표) ---
stage_utils.create_new_stage()
stage_utils.set_stage_up_axis("Z")
stage_utils.set_stage_units(meters_per_unit=1.0)
stage_utils.add_reference_to_stage(usd_path=path_join(get_assets_root_path(), MAPS[args.map]), path="/World/Map")
SimulationManager.setup_simulation(dt=1.0 / 60.0, device="cpu")
app_utils.play()  # PhysX 가 충돌 형상을 읽도록 몇 프레임 진행
for _ in range(10):
    simulation_app.update()

stage = omni.usd.get_context().get_stage()
rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
    stage.GetPrimAtPath("/World/Map")).ComputeAlignedRange()
lo, hi = rng.GetMin(), rng.GetMax()
print(f"[export_pcd] map={args.map} bounds x[{lo[0]:.2f}, {hi[0]:.2f}] y[{lo[1]:.2f}, {hi[1]:.2f}] "
      f"z[{lo[2]:.2f}, {hi[2]:.2f}] cell={args.cell}", flush=True)

# --- 3D 점유 격자 ---
gen = _omap.Generator(omni.physx.get_physx_interface(), omni.usd.get_context().get_stage_id())
gen.update_settings(args.cell, 4, 5, 6)  # 값은 쓰지 않는다 (점 위치만 쓴다)
gen.set_transform((0.0, 0.0, 0.0), (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))
t0 = time.time()
gen.generate3d()
occ = gen.get_occupied_positions()
pts = np.array([(p.x, p.y, p.z) for p in occ], dtype=np.float64)
print(f"[export_pcd] occupied cells {len(pts)} in {time.time() - t0:.1f} s", flush=True)
if len(pts) == 0:
    raise SystemExit("점유 칸이 없다 (충돌 형상이 없는 맵인지 확인)")

# --- 높이 분포 → 바닥 윗면 찾기 ---
levels, counts = np.unique(np.round(pts[:, 2], 4), return_counts=True)
print("[export_pcd] 높이별 칸 수 (많은 순 8개): "
      + ", ".join(f"z={levels[i]:.3f}:{counts[i]}" for i in np.argsort(counts)[::-1][:8]), flush=True)
low = levels <= lo[2] + 1.0  # 맵 바닥 근처 1 m 안에서 가장 많은 높이 = 바닥 판
peak = np.argmax(np.where(low, counts, 0))
top = peak
while top + 1 < len(levels) and levels[top + 1] - levels[top] < args.cell * 1.5 and counts[top + 1] >= 0.3 * counts[peak]:
    top += 1  # 바닥 판이 여러 칸 두께면 맨 윗칸까지 올라간다
floor_top_center = float(levels[top])
floor_surface = floor_top_center + args.cell / 2.0  # 바닥 윗면 (world z)
print(f"[export_pcd] 바닥 판 칸 z={levels[peak]:.3f}..{floor_top_center:.3f} → 바닥 윗면 world z={floor_surface:+.3f} m",
      flush=True)

# --- PCD 1: 측위·SLAM 용 (world 좌표 그대로, 바닥 윗칸 아래의 지반은 뺀다) ---
os.makedirs(out_dir, exist_ok=True)
slam = pts[pts[:, 2] >= floor_top_center - 1.0e-3]
print(f"[export_pcd] 바닥 아래 지반 {len(pts) - len(slam)} 칸 제외", flush=True)
write_pcd(os.path.join(out_dir, "pointcloud_map.pcd"), slam,
          np.where(np.abs(slam[:, 2] - floor_top_center) < 1.0e-3, 0.0, slam[:, 2] - floor_surface))

# --- PCD 2: OSM 작성용 (바닥 윗칸 → z=0, 바닥 위 osm_cut 까지만) ---
on_floor = np.abs(pts[:, 2] - floor_top_center) < 1.0e-3
keep = on_floor | ((pts[:, 2] > floor_top_center + 1.0e-3) & (pts[:, 2] <= floor_surface + args.osm_cut))
osm = pts[keep].copy()
osm[:, 2] -= floor_surface
osm[on_floor[keep], 2] = 0.0
write_pcd(os.path.join(out_dir, "pointcloud_map_for_osm.pcd"), osm, osm[:, 2])

with open(os.path.join(out_dir, "map_projector_info.yaml"), "w") as f:
    f.write("projector_type: Local\n")
info = {
    "map": args.map, "usd": MAPS[args.map], "cell_m": args.cell,
    "bounds_min": [lo[0], lo[1], lo[2]], "bounds_max": [hi[0], hi[1], hi[2]],
    "floor_surface_world_z": floor_surface, "osm_cut_m": args.osm_cut,
    "points_slam": int(len(slam)), "points_below_floor_removed": int(len(pts) - len(slam)),
    "points_osm": int(len(osm)), "points_osm_floor": int(on_floor.sum()),
}
with open(os.path.join(out_dir, "export_pcd_info.json"), "w") as f:
    json.dump(info, f, indent=2)

# --- 미리보기: OSM 작성용 PCD 를 위에서 본 그림 ---
try:
    from PIL import Image

    ix = np.floor((osm[:, 0] - lo[0]) / args.cell).astype(int)
    iy = np.floor((hi[1] - osm[:, 1]) / args.cell).astype(int)  # 그림 위쪽 = +y
    w, h = int((hi[0] - lo[0]) / args.cell) + 1, int((hi[1] - lo[1]) / args.cell) + 1
    top_z = np.full((h, w), -1.0)
    np.maximum.at(top_z, (iy, ix), osm[:, 2])
    img = np.full((h, w), 255, np.uint8)  # 흰색 = 비어 있음
    img[top_z >= 0.0] = 190  # 바닥
    wall = top_z > 0.05
    img[wall] = (150 - np.clip(top_z[wall] / args.osm_cut, 0, 1) * 150).astype(np.uint8)  # 높을수록 진하게
    Image.fromarray(img).save(os.path.join(out_dir, "preview_osm.png"))
except Exception as e:  # noqa: BLE001 미리보기는 없어도 된다
    print(f"[export_pcd] 미리보기 생략: {e}", flush=True)

print(f"[export_pcd] 저장 {out_dir}: SLAM {len(slam)} 점, OSM {len(osm)} 점 (바닥 {int(on_floor.sum())})", flush=True)
app_utils.stop()
simulation_app.close()
