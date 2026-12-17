# 점유 PCD 의 자유공간을 복도·홀로 한정해 costmap 격자에 맞춘 parking_lot 직사각형과 건물 밖 더미 lanelet 으로 바꾸는 Autoware 공간 제약 (freespace A*) 지도 도구
"""사용
    ros2 run autoware_isaac_interface make_freespace_map [--spec 설계.yaml] [--out-dir 폴더] [--no-check-legs]

- 설계 YAML 기본값은 패키지 share 의 config/freespace/hospital_freespace.yaml 이다.
  갈 수 있는 곳은 indoor (천장 칸 닫힘, 건물 안) 이고, surface: {pcd, closing_kernel, closing_iterations} 를 주면 그 PCD 의 포장면
  칸이다 (실내·실외가 섞인 부지: config/freespace/hospital_site_freespace.yaml, isaac_scenes/sitegen/site_occupancy.py).
- 출력 폴더 (기본 spec out_dir) 에 쓰는 것.
  lanelet2_map.osm (parking_lot 직사각형 + 더미 road lanelet), map_projector_info.yaml (Local),
  pointcloud_map.pcd (spec pointcloud_map 으로의 상대 symlink), drive_goals.yaml (planner: freespace),
  freespace_masks.npz (영역 표지: 중심 집합·되불린 영역, 측위 지도 도구가 읽는다), freespace_report.json, freespace_preview.png.
  구간 검사 (기본, --no-check-legs 로 끔) 는 설치된 freespace A* (pybind) 로 route 구간 (명목 출발과 흔든 출발) 을 계획해 검사하고
  freespace_plans.json ({spec, osm_sha256, freespace_param_sha256, plans: {구간: {start, goal: [x, y, yaw deg],
  path: [[x, y, yaw rad, is_back], ...]}}}) 과 drive_goals.yaml 의 narrow_passages ({leg, at, clearance_lower_bound_m,
  threshold_margin_m, perturbed_clearance_lower_bound_m, box: [xmin, ymin, xmax, ymax]}) 를 더 낸다.
- 검사 (하나라도 실패하면 종료 코드 1). 형식, lanelet2 로딩, 재칠, 영역, 시나리오 조건, goal 자세 (정차 오차 격자), 창,
  구간 계획. spec costmap 값은 설치된 costmap_generator.param.yaml 과 같아야 하고, A* 는 설치된
  freespace_planner.param.yaml 값으로 만든다 (패치한 값과 같은 계획기를 본다).
- spec 에 places ([{name, xy}]) 가 있으면 목적지 지점과 지점 사이 링크도 검사하고 (check_places, place_graph 규칙,
  --no-check-legs 와 무관), drive_goals.yaml 에 place_window_m·places·place_links 를 더한다 (목적지 웹 페이지 goal_web 이 읽는다).
- ROS 노드를 만들지 않는다. Autoware 코드 근거는 각 함수 설명에 적었다
  (U = autoware_universe, C = autoware_core).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy import ndimage

from autoware_isaac_interface import place_graph as pg
from autoware_isaac_interface.pcd_io import read_pcd

SRC_RES = 0.1  # 점유 격자 [m] (원점은 0.1 m 배수)
PKG = "autoware_isaac_interface"
# 지점 링크 검사에 쓰는 흔든 출발 수 (spec perturbed_starts 의 앞에서부터). 8개 전부면 부지 지점 10곳 링크 계획이
# 703.8 s (계획 496개) 로 미리 정한 8분 예산을 넘어 앞 4개로 줄였다 (2026-11-06)
PLACE_PERTURBED_STARTS = 4


# ---------------------------------------------------------------- 설정
def share(pkg):
    from ament_index_python.packages import get_package_share_directory

    return get_package_share_directory(pkg)


def ros_params(path):
    return yaml.safe_load(open(path))["/**"]["ros__parameters"]


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def load_spec(path):
    s = yaml.safe_load(open(path))
    for k in ("occupancy_pcd", "lidar_pcd", "pointcloud_map", "out_dir"):
        if s.get(k):
            s[k] = os.path.expanduser(s[k])
    if s.get("surface"):
        s["surface"]["pcd"] = os.path.expanduser(s["surface"]["pcd"])
    return s


def installed():
    """설치된 (패치된) costmap_generator·freespace_planner 값과 차량 치수 (vehicle_info) 를 읽는다."""
    base = os.path.join(share("autoware_launch"), "config/planning/scenario_planning")
    paths = {"costmap": os.path.join(base, "common/costmap_generator.param.yaml"),
             "freespace": os.path.join(base, "parking/freespace_planner/freespace_planner.param.yaml"),
             "vehicle": os.path.join(share("ridgeback_franka_description"), "config/vehicle_info.param.yaml")}
    cm, fp, vi = (ros_params(paths[k]) for k in ("costmap", "freespace", "vehicle"))
    return {"costmap": cm, "freespace": fp, "vehicle": vehicle_of(vi), "paths": paths,
            "sha256": {k: sha16(v) for k, v in paths.items()}}


def vehicle_of(vi):
    """vehicle_info 매개변수 → A* 차량 치수 (VehicleInfoUtils 와 같은 길이·폭 계산)."""
    return {"length": vi["front_overhang"] + vi["wheel_base"] + vi["rear_overhang"],
            "width": vi["wheel_tread"] + vi["left_overhang"] + vi["right_overhang"],
            "wheel_base": vi["wheel_base"], "max_steer": vi["max_steer_angle"], "rear_overhang": vi["rear_overhang"]}


# ---------------------------------------------------------------- 0.1 m 점유 격자와 영역 한정
def source_masks(spec):
    """0.1 m 격자의 장애물·갈 수 있는 곳·자유. 장애물 = 점유 ∪ LiDAR.
    갈 수 있는 곳은 spec 에 surface 가 있으면 그 PCD 의 포장면 칸 (실외가 섞인 부지, isaac_scenes/sitegen/site_occupancy.py),
    없으면 천장 칸을 닫힘한 건물 안 (map_analysis 규칙) 이다. 키 이름 indoor 는 하위 호환으로 둔다 (갈 수 있는 곳)."""
    occ = read_pcd(spec["occupancy_pcd"])
    x, y, z = (occ[k].astype(np.float64) for k in ("x", "y", "z"))
    x0 = round(math.floor(x.min() / SRC_RES) * SRC_RES - 1.0, 1)
    y0 = round(math.floor(y.min() / SRC_RES) * SRC_RES - 1.0, 1)
    W = int(math.ceil((x.max() + 1.0 - x0) / SRC_RES)) + 1
    H = int(math.ceil((y.max() + 1.0 - y0) / SRC_RES)) + 1

    def cells(px, py, sel):
        ix = np.floor((px[sel] - x0) / SRC_RES + 1e-9).astype(int)
        iy = np.floor((py[sel] - y0) / SRC_RES + 1e-9).astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        m = np.zeros((H, W), bool)
        m[iy[ok], ix[ok]] = True
        return m

    oz = spec["obstacle_z"]
    obst = cells(x, y, (z > oz[0]) & (z < oz[1]))
    n_lidar_only = 0
    if spec.get("lidar_pcd"):
        lid = read_pcd(spec["lidar_pcd"])
        lx, ly, lz = (lid[k].astype(np.float64) for k in ("x", "y", "z"))
        lzr = spec["lidar_obstacle_z"]
        lo = cells(lx, ly, (lz > lzr[0]) & (lz < lzr[1]))
        n_lidar_only = int((lo & ~obst).sum())
        obst |= lo
    if spec.get("surface"):
        sf = spec["surface"]
        s = read_pcd(sf["pcd"])
        sx, sy = s["x"].astype(np.float64), s["y"].astype(np.float64)
        base, mode = cells(sx, sy, np.ones(len(sx), bool)), "surface"
        k, it = sf.get("closing_kernel", 1), sf.get("closing_iterations", 0)
    else:
        cz = spec["indoor"]["ceiling_z"]
        base, mode = cells(x, y, (z > cz[0]) & (z < cz[1])), "indoor"
        k, it = spec["indoor"]["closing_kernel"], spec["indoor"]["closing_iterations"]
    allowed = ndimage.binary_closing(base, structure=np.ones((k, k)), iterations=it) if it else base
    return {"origin": (x0, y0), "obst": obst, "indoor": allowed, "free": allowed & ~obst, "lidar_only_cells": n_lidar_only,
            "allowed_mode": mode}


def cell_of(src, x, y):
    x0, y0 = src["origin"]
    return int(math.floor((y - y0) / SRC_RES)), int(math.floor((x - x0) / SRC_RES))


def cell_in(src, x, y):
    """격자 안이면 (i, j), 밖이면 None (음수 지표는 파이썬에서 반대편 칸을 읽는다)."""
    i, j = cell_of(src, x, y)
    H, W = src["free"].shape
    return (i, j) if 0 <= i < H and 0 <= j < W else None


def region_open(src, seed_xy, r, exclude_boxes=()):
    """출발점에서 벽 거리 >= r 로 8-이웃 연결된 칸 (중심 집합) 과 그것을 r 만큼 되불린 영역 ∩ 자유.
    r = 로봇 반폭 + 여유/2 이면 A* 2D 휴리스틱이 갈 수 있는 곳 (U astar_search.cpp:245) 과 같다."""
    free = src["free"].copy()
    for bx0, by0, bx1, by1 in exclude_boxes:
        i0, j0 = cell_of(src, bx0, by0)
        i1, j1 = cell_of(src, bx1, by1)
        free[max(i0, 0):max(i1 + 1, 0), max(j0, 0):max(j1 + 1, 0)] = False
    edt = ndimage.distance_transform_edt(free) * SRC_RES
    lab, _ = ndimage.label(edt >= r - 1e-9, structure=np.ones((3, 3)))
    seed = cell_in(src, *seed_xy)
    if seed is None:
        raise ValueError(f"seed {seed_xy} 가 점유 격자 밖이다")
    si, sj = seed
    if not lab[si, sj]:
        raise ValueError(f"seed {seed_xy} 의 벽 거리 {edt[si, sj]:.2f} m 가 reach {r} 보다 작다")
    core = lab == lab[si, sj]
    region = (ndimage.distance_transform_edt(~core) * SRC_RES <= r + 1e-9) & free
    return core, region


# ---------------------------------------------------------------- costmap 격자에 맞춘 거친 자유 격자와 직사각형
def lattice_offset(res, n_cells):
    """costmap_generator 칸 경계 = offset + k*res. 격자 중심은 늘 res 배수 (U costmap_generator.cpp:331-340) 라서
    칸 수가 짝수면 경계가 res 배수, 홀수면 res/2 어긋난다."""
    return 0.0 if n_cells % 2 == 0 else res / 2.0


def coarse_mask(src, free, res, off):
    """거친 칸 [off + k*res, +res)² 이 자유 = 겹치는 0.1 m 칸이 모두 자유 (보수적)."""
    x0, y0 = src["origin"]
    H, W = free.shape
    kx0, kx1 = math.ceil((x0 - off) / res - 1e-9), math.floor((x0 + W * SRC_RES - off) / res + 1e-9)
    ky0, ky1 = math.ceil((y0 - off) / res - 1e-9), math.floor((y0 + H * SRC_RES - off) / res + 1e-9)
    sat = np.zeros((H + 1, W + 1), np.int32)
    sat[1:, 1:] = (~free).astype(np.int32).cumsum(0).cumsum(1)
    cx = off + np.arange(kx0, kx1 + 1) * res
    cy = off + np.arange(ky0, ky1 + 1) * res
    jx = np.clip(np.floor((cx - x0) / SRC_RES + 1e-6).astype(int), 0, W)
    jx_hi = np.clip(np.ceil((cx - x0) / SRC_RES - 1e-6).astype(int), 0, W)
    iy = np.clip(np.floor((cy - y0) / SRC_RES + 1e-6).astype(int), 0, H)
    iy_hi = np.clip(np.ceil((cy - y0) / SRC_RES - 1e-6).astype(int), 0, H)
    a_j, b_j, a_i, b_i = jx[:-1], jx_hi[1:], iy[:-1], iy_hi[1:]
    A = sat[np.ix_(b_i, b_j)] - sat[np.ix_(a_i, b_j)] - sat[np.ix_(b_i, a_j)] + sat[np.ix_(a_i, a_j)]
    mask = (A == 0) & ((b_j - a_j) > 0)[None, :] & ((b_i - a_i) > 0)[:, None]
    return {"mask": mask, "x_edges": cx, "y_edges": cy}


def rectangles(mask):
    """행마다 자유 구간을 구하고 위아래 같은 구간을 합친다 → [(i0, i1, j0, j1)] (끝 미포함, 구멍 없는 직사각형)."""
    rects, active = [], {}
    for i in range(mask.shape[0] + 1):
        runs = set()
        if i < mask.shape[0]:
            dif = np.diff(np.concatenate([[False], mask[i], [False]]).astype(np.int8))
            runs = set(zip(np.nonzero(dif == 1)[0].tolist(), np.nonzero(dif == -1)[0].tolist()))
        nxt = {}
        for key, i0 in active.items():
            if key in runs:
                nxt[key] = i0
            else:
                rects.append((i0, i, key[0], key[1]))
        for key in runs:
            nxt.setdefault(key, i)
        active = nxt
    return rects


def rects_metric(cm, rects, inflate):
    """거친 격자 직사각형 → [x0, x1, y0, y1] (m), 모든 변을 inflate 만큼 키운다."""
    xe, ye = cm["x_edges"], cm["y_edges"]
    return np.array([[xe[j0] - inflate, xe[j1] + inflate, ye[i0] - inflate, ye[i1] + inflate] for i0, i1, j0, j1 in rects])


def strictly_inside_any(rm, x, y):
    """Autoware 판정 (getLinkedParkingLot 이 거리 0 인 첫 다각형을 고른 뒤 within, C lanelet2_extension query.cpp:584-612,
    U scenario_selector node.cpp:84-99, costmap_generator.cpp:110-125) 이 순서와 무관하게 참이려면 점을 담는 모든
    다각형에서 점이 경계 위가 아니어야 한다. 반환 (참 여부, 담는 다각형 수, 경계 위 다각형 수)."""
    inc = (rm[:, 0] <= x) & (x <= rm[:, 1]) & (rm[:, 2] <= y) & (y <= rm[:, 3])
    strict = (rm[:, 0] < x) & (x < rm[:, 1]) & (rm[:, 2] < y) & (y < rm[:, 3])
    n_in, n_edge = int(inc.sum()), int((inc & ~strict).sum())
    return (n_in > 0 and n_edge == 0), n_in, n_edge


def costmap_grid(rm, center_xy, res, n):
    """차량 위치 중심 n x n 격자 (costmap_generator 재칠). 칸 중심이 어떤 직사각형 안 (엄격) 이면 자유
    (U object_map_utils.cpp:45-64, polygon_iterator 칸 중심 기준), 아니면 점유 (배경 grid_max). 반환 (점유 [iy, ix], 원점)."""
    cx, cy = round(center_xy[0] / res) * res, round(center_xy[1] / res) * res
    ox, oy = cx - n * res / 2.0, cy - n * res / 2.0
    xs = ox + (np.arange(n) + 0.5) * res
    ys = oy + (np.arange(n) + 0.5) * res
    free = np.zeros((n, n), bool)
    for x0, x1, y0, y1 in rm:
        j0, j1 = np.searchsorted(xs, x0, side="right"), np.searchsorted(xs, x1, side="left")
        i0, i1 = np.searchsorted(ys, y0, side="right"), np.searchsorted(ys, y1, side="left")
        if j1 > j0 and i1 > i0:
            free[i0:i1, j0:j1] = True
    return ~free, (ox, oy)


# ---------------------------------------------------------------- OSM 쓰기와 형식·로딩 검사
def write_osm(path, rm, dummy):
    root = ET.Element("osm", {"generator": "make_freespace_map", "version": "0.6"})
    ET.SubElement(root, "MetaInfo", {"format_version": "1", "map_version": "1"})
    nid = [1]

    def node(x, y):
        i = nid[0]
        nid[0] += 1
        e = ET.SubElement(root, "node", {"id": str(i), "lat": "0.0", "lon": "0.0"})
        for k, v in (("local_x", f"{x:.4f}"), ("local_y", f"{y:.4f}"), ("ele", "0.0")):
            ET.SubElement(e, "tag", {"k": k, "v": v})
        return i

    wid = 1_000_000
    for x0, x1, y0, y1 in rm:
        ids = [node(x0, y0), node(x1, y0), node(x1, y1), node(x0, y1)]  # 반시계, 닫는 점 반복 없음
        w = ET.SubElement(root, "way", {"id": str(wid)})
        wid += 1
        for k in ids:
            ET.SubElement(w, "nd", {"ref": str(k)})
        ET.SubElement(w, "tag", {"k": "type", "v": "parking_lot"})
        ET.SubElement(w, "tag", {"k": "area", "v": "yes"})
    (xa, xb), yc, half = dummy["x"], dummy["y"], dummy["width"] / 2.0
    left, right = [node(xa, yc + half), node(xb, yc + half)], [node(xa, yc - half), node(xb, yc - half)]  # 진행 +x, 왼쪽 +y
    for k, pts in ((9_000_001, left), (9_000_002, right)):
        w = ET.SubElement(root, "way", {"id": str(k)})
        for q in pts:
            ET.SubElement(w, "nd", {"ref": str(q)})
        ET.SubElement(w, "tag", {"k": "type", "v": "line_thin"})
        ET.SubElement(w, "tag", {"k": "subtype", "v": "solid"})
    rel = ET.SubElement(root, "relation", {"id": str(dummy["id"])})
    for role, k in (("left", 9_000_001), ("right", 9_000_002)):
        ET.SubElement(rel, "member", {"type": "way", "role": role, "ref": str(k)})
    for k, v in (("type", "lanelet"), ("subtype", "road"), ("location", "urban"), ("one_way", "yes"), ("speed_limit", "3")):
        ET.SubElement(rel, "tag", {"k": k, "v": v})
    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)


def check_format(osm, n_rects, dummy_id):
    root = ET.parse(osm).getroot()
    bad = []
    if root.find("MetaInfo") is None:
        bad.append("MetaInfo 없음")
    elems = {k: root.findall(k) for k in ("node", "way", "relation")}
    nodes, ways, rels = ({e.get("id"): e for e in elems[k]} for k in ("node", "way", "relation"))
    ids = [e.get("id") for k in elems for e in elems[k]]
    if len(ids) != len(set(ids)):  # 같은 종류 안과 종류 사이 모두
        bad.append("id 중복")
    tag = lambda e: {t.get("k"): t.get("v") for t in e.findall("tag")}  # noqa: E731
    xy = {}
    for i, e in nodes.items():
        t = tag(e)
        if not {"local_x", "local_y", "ele"} <= set(t):
            bad.append(f"node {i} 의 local_x·local_y·ele 없음")
        else:
            xy[i] = (float(t["local_x"]), float(t["local_y"]))
    lots = 0
    for w in elems["way"]:
        i = w.get("id")
        refs = [n.get("ref") for n in w.findall("nd")]
        if any(r not in nodes for r in refs):
            bad.append(f"way {i} 가 없는 node 를 참조")
            continue
        t = tag(w)
        if t.get("type") == "parking_lot":
            lots += 1
            if t.get("area") != "yes" or len(refs) != 4:
                bad.append(f"parking_lot {i} 형식 (area yes, 꼭짓점 4)")
            elif sum(xy[a][0] * xy[b][1] - xy[b][0] * xy[a][1] for a, b in zip(refs, refs[1:] + refs[:1])) <= 0:
                bad.append(f"parking_lot {i} 가 반시계가 아님")
    if lots != n_rects:
        bad.append(f"parking_lot {lots} 개 ≠ 직사각형 {n_rects} 개")
    if list(rels) != [str(dummy_id)]:
        bad.append(f"relation 이 더미 lanelet {dummy_id} 하나가 아님 ({list(rels)[:5]})")
    for i, r in rels.items():
        t = tag(r)
        mem = {m.get("role"): m.get("ref") for m in r.findall("member")}
        if t.get("type") != "lanelet" or t.get("subtype") != "road" or "one_way" not in t or "speed_limit" not in t:
            bad.append(f"lanelet {i} 태그")
        if set(mem) != {"left", "right"} or any(v not in ways for v in mem.values()):
            bad.append(f"lanelet {i} 경계")
    return {"ok": not bad, "problems": bad[:20], "parking_lots": lots, "relations": len(rels)}


def left_bound_on_left(osm):
    """lanelet 왼쪽 경계가 진행 방향 왼쪽인지 OSM 좌표 (local_x/y) 로 본다 (lanelet2 파이썬 로더는 lat/lon 0 이라 퇴화)."""
    root = ET.parse(osm).getroot()
    xy = {e.get("id"): (float(next(t.get("v") for t in e.iter("tag") if t.get("k") == "local_x")),
                        float(next(t.get("v") for t in e.iter("tag") if t.get("k") == "local_y"))) for e in root.iter("node")}
    ways = {e.get("id"): [n.get("ref") for n in e.iter("nd")] for e in root.iter("way")}
    out = {}
    for r in root.iter("relation"):
        mem = {m.get("role"): m.get("ref") for m in r.iter("member")}
        L, R = np.array([xy[n] for n in ways[mem["left"]]]), np.array([xy[n] for n in ways[mem["right"]]])
        c0, c1 = (L[0] + R[0]) / 2, (L[-1] + R[-1]) / 2
        d, v = c1 - c0, L[0] - c0
        out[r.get("id")] = bool(d[0] * v[1] - d[1] * v[0] > 0)
    return out


def check_lanelet2(osm, n_rects, poses):
    """lanelet2 로 읽어 층을 세고 (Autoware 로더처럼 local_x·local_y 로 좌표를 덮어쓴다), 자세와 lanelet 거리를 잰다."""
    import lanelet2
    from lanelet2.io import Origin
    from lanelet2.projection import LocalCartesianProjector

    m, errs = lanelet2.io.loadRobust(osm, LocalCartesianProjector(Origin(0.0, 0.0)))
    for p in m.pointLayer:
        p.x, p.y = float(p.attributes["local_x"]), float(p.attributes["local_y"])
    lots = [p for p in m.polygonLayer if p.attributes["type"] == "parking_lot"]
    lls = list(m.laneletLayer)
    dist = {n: round(min(lanelet2.geometry.distance(ll, lanelet2.core.BasicPoint2d(x, y)) for ll in lls), 3)
            for n, (x, y, _) in poses.items()}
    left = left_bound_on_left(osm)
    ok = len(list(errs)) == 0 and len(lots) == n_rects and len(lls) == 1 and all(left.values())
    return {"ok": ok, "errors": len(list(errs)), "parking_lots": len(lots), "lanelets": len(lls),
            "left_bound_on_left": left, "dist_to_lanelet_m": dist}


# ---------------------------------------------------------------- A* (설치된 pybind) 와 충돌 재현
def occupancy_msg(occ, origin, res):
    from nav_msgs.msg import OccupancyGrid

    msg = OccupancyGrid()
    msg.header.frame_id = "map"
    msg.info.resolution = float(res)
    msg.info.height, msg.info.width = occ.shape
    msg.info.origin.position.x, msg.info.origin.position.y = float(origin[0]), float(origin[1])
    msg.info.origin.orientation.w = 1.0
    msg.data = (occ.astype(np.int8) * 100).ravel().tolist()
    return msg


def make_astar(fp, veh):
    """freespace_planner_node 와 같은 외형 확장 (U freespace_planner_node.cpp:438-461) 과 설치된 param 으로 AstarSearch."""
    import autoware_freespace_planning_algorithms.astar_search as fs

    m = fp["vehicle_shape_margin_m"]
    vs = fs.VehicleShape(veh["length"] + m, veh["width"] + m, veh["wheel_base"], veh["max_steer"], veh["rear_overhang"] + m / 2.0)
    pc, ap = fs.PlannerCommonParam(), fs.AstarParam()
    for obj, src in ((pc, fp), (ap, fp["astar"])):  # pybind 기본값은 0 이라 빠진 키는 조용히 0 이 된다. 공개 속성마다 값을 요구한다
        keys = [a for a in dir(obj) if not a.startswith("_")]
        missing = [k for k in keys if k not in src]
        if missing:
            raise SystemExit(f"freespace_planner.param.yaml 에 {type(obj).__name__} 키 {missing} 가 없다")
        for k in keys:
            setattr(obj, k, src[k])
    return fs.AstarSearch(pc, vs, ap)


def make_pose(x, y, yaw_rad):
    from geometry_msgs.msg import Pose

    p = Pose()
    p.position.x, p.position.y = float(x), float(y)
    p.orientation.z, p.orientation.w = math.sin(yaw_rad / 2.0), math.cos(yaw_rad / 2.0)
    return p


def std_round(v):
    v = np.asarray(v, dtype=float)
    return np.where(v >= 0, np.floor(v + 0.5), -np.floor(-v + 0.5)).astype(int)


def normalize_0_2pi(a):
    v = math.fmod(a, 2 * math.pi)
    return v if 0.0 <= v < 2 * math.pi else v - math.copysign(2 * math.pi, v)


_TABLES = {}  # (res, margin, theta) → 외형 표본 칸 표 (computeCollisionIndexes 는 첫 setMap 때 한 번 만든다)


class CollisionReplica:
    """AstarSearch::detectCollision 을 옮긴 것 (U freespace_planning_algorithms abstract_algorithm.cpp:40-54, 109-141, 230-347).
    외형 표본 칸 표, 꼭짓점 칸, 경계 여유 칸, EDT 지름길."""

    def __init__(self, occ, origin, res, veh, margin, theta_size):
        res = float(np.float32(res))  # A* 는 OccupancyGrid info.resolution (float32) 로 칸을 고른다. 반 칸 좌표에서 같은 칸을 고르게 맞춘다
        self.occ, self.origin, self.res, self.theta = occ, origin, res, theta_size
        L, Wd = veh["length"] + margin, veh["width"] + margin
        b2b = veh["rear_overhang"] + margin / 2.0
        b2f = L - b2b
        if b2b <= b2f:
            self.min_dim, self.max_dim = min(0.5 * Wd, b2b), math.hypot(b2f, 0.5 * Wd)
        else:
            self.min_dim, self.max_dim = min(0.5 * Wd, b2f), math.hypot(b2b, 0.5 * Wd)
        self.edt = ndimage.distance_transform_edt(~occ) * res
        self.margin_cells = math.ceil(math.hypot(0.5 * Wd, b2f) / res)
        key = (round(res, 6), round(L, 6), round(Wd, 6), round(b2b, 6), theta_size)
        if key not in _TABLES:
            coll, vert = [], []
            back, front, right, left = -b2b, b2f, -Wd / 2.0, Wd / 2.0
            for t in range(theta_size):
                th = t * 2 * math.pi / theta_size
                c, s = math.cos(th), math.sin(th)

                def add(xx, yy, lst):
                    ox, oy = c * xx - s * yy, s * xx + c * yy
                    lst.append((int(std_round(ox / res)), int(std_round(oy / res))))

                pts = []
                xx = back
                while xx <= front:
                    yy = right
                    while yy <= left:
                        add(xx, yy, pts)
                        yy += res / 2
                    add(xx, left, pts)
                    xx += res / 2
                yy = right
                while yy <= left:
                    add(front, yy, pts)
                    yy += res / 2
                add(front, left, pts)
                coll.append(np.array(sorted(set(pts))))
                v = []
                for a, b in ((front, left), (front, right), (back, right), (back, left)):
                    add(a, b, v)
                vert.append(np.array(v))
            _TABLES[key] = (coll, vert)
        self.coll, self.vert = _TABLES[key]

    def collides(self, x, y, yaw):
        H, W = self.occ.shape
        ix = int(std_round((x - self.origin[0]) / self.res))
        iy = int(std_round((y - self.origin[1]) / self.res))
        it = int(std_round(normalize_0_2pi(yaw) / (2 * math.pi / self.theta))) % self.theta
        within = not (ix < self.margin_cells or W - ix < self.margin_cells or iy < self.margin_cells or H - iy < self.margin_cells)
        if not within:
            v = self.vert[it] + (ix, iy)
            if ((v[:, 0] < 0) | (v[:, 0] >= W) | (v[:, 1] < 0) | (v[:, 1] >= H)).any():
                return True, "boundary"
        if not (0 <= ix < W and 0 <= iy < H):
            return True, "boundary"
        e = self.edt[iy, ix]
        if e > self.max_dim:
            return False, "edt_far"
        if e < self.min_dim:
            return True, "edt_near"
        c = self.coll[it] + (ix, iy)
        if ((c[:, 0] < 0) | (c[:, 0] >= W) | (c[:, 1] < 0) | (c[:, 1] >= H)).any():
            return True, "boundary"  # C++ 은 범위 검사 없이 다음 행 칸을 읽는다. 창 가장자리라 충돌로 본다
        return bool(self.occ[c[:, 1], c[:, 0]].any()), "cells"


# ---------------------------------------------------------------- validator 곡률 재현 (velocity_smoother 재표본 → validator)
def akima(base_keys, base_values, query_keys):
    """autoware_interpolation splineByAkima (C spline_interpolation.cpp:69-140)."""
    k, v = np.asarray(base_keys, float), np.asarray(base_values, float)
    n = len(k)
    m = np.diff(v) / np.diff(k)
    s = np.zeros(n)
    for i in range(n):
        if i == 0:
            s[i] = m[0]
        elif i == n - 1:
            s[i] = m[-1]
        elif i in (1, n - 2):
            s[i] = (m[i - 1] + m[i]) / 2.0
        else:
            den = abs(m[i + 1] - m[i]) + abs(m[i - 1] - m[i - 2])
            s[i] = (m[i - 1] + m[i]) / 2.0 if abs(den) < 1e-5 else (
                abs(m[i + 1] - m[i]) * m[i - 1] + abs(m[i - 1] - m[i - 2]) * m[i]) / den
    h = np.diff(k)
    a = (s[:-1] + s[1:] - 2.0 * m) / h ** 2
    b = (3.0 * m - 2.0 * s[:-1] - s[1:]) / h
    out, j = [], 0
    for q in query_keys:
        while j + 1 < n - 1 and k[j + 1] < q:
            j += 1
        ds = q - k[j]
        out.append(v[j] + (s[j] + (b[j] + a[j] * ds) * ds) * ds)
    return np.array(out)


def arclen(p):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def resample_akima(p, s_query):
    s = arclen(p)
    keep = np.concatenate([[True], np.diff(s) > 1e-6])
    p, s = p[keep], s[keep]
    if len(p) < 3:
        return np.column_stack([np.interp(s_query, s, p[:, 0]), np.interp(s_query, s, p[:, 1])])
    return np.column_stack([akima(s, p[:, 0], s_query), akima(s, p[:, 1], s_query)])


def vs_resample_arcs(total_len, front_len, v, dense_dt, dense_min, resample_time, sparse_dt, sparse_min, min_len, max_len,
                     stop_dist):
    """resampling::resampleTrajectory (v_current 판, C velocity_smoother resample.cpp:31-140) 의 호 길이 목록."""
    Nt = resample_time / max(dense_dt, 0.001)
    ds_nom = max(v * dense_dt, dense_min)
    N = max(Nt, min_len / max(ds_nom, 0.001))
    out = list(np.arange(0.0, front_len + 1e-9, 0.1))
    if not out:
        return None
    if abs(out[-1] - front_len) < 1e-3:
        out[-1] = front_len
    else:
        out.append(front_len)
    dist, zero_inc, end_inc, i = 0.0, False, False, 1
    while i <= N:
        dist += ds_nom if i <= Nt else max(sparse_min, sparse_dt * v)
        if dist > max_len:
            break
        if dist + front_len >= total_len:
            end_inc = True
            break
        if i > Nt and dist >= min_len:
            out.append(min_len + front_len)
            break
        if stop_dist is not None and dist > stop_dist and not zero_inc:
            if abs(dist - stop_dist) > 1e-3:
                out.append(stop_dist + front_len)
            else:
                dist = stop_dist
            zero_inc = True
        out.append(dist + front_len)
        i += 1
    return np.array(out), end_inc


def validator_max_curvature(points):
    """validator: 1 m 넘게 떨어진 점만 남김 (U planning_validator utils.cpp:31-49) → 앞뒤 1 m 넘는 점과 부호 있는 Menger
    곡률 (U trajectory_checker utils.cpp:58-131) → 부호 있는 최댓값. 반환 (부호 최대, 절댓값 최대)."""
    kept = [points[0]]
    for q in points[1:]:
        if np.hypot(*(q - kept[-1])) > 1.0:
            kept.append(q)
    P = np.array(kept)
    n = len(P)
    if n < 3:
        return 0.0, 0.0
    s = arclen(P)
    kv = np.zeros(n)
    first, last = 0, n - 1
    for i in range(1, n - 1):
        prev = 0
        for j in range(i - 1, 0, -1):
            if s[i] - s[j] > 1.0:
                if first == 0:
                    first = i
                prev = j
                break
        nxt = n - 1
        for j in range(i + 1, n):
            if s[j] - s[i] > 1.0:
                last, nxt = i, j
                break
        p1, p2, p3 = P[prev], P[i], P[nxt]
        d = np.hypot(*(p2 - p1)) * np.hypot(*(p3 - p2)) * np.hypot(*(p1 - p3))
        kv[i] = 0.0 if d < 1e-12 else 2.0 * ((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])) / d
    for i in range(first, 0, -1):
        kv[i - 1] = kv[i]
    for i in range(last, n - 1):
        kv[i + 1] = kv[i]
    return float(kv.max()), float(np.abs(kv).max())


def chain_curvature(path_xy, ego_s_list, v=0.8333, sparse_min=4.0):
    """freespace 부분 궤적 → velocity_smoother (0.1 m Akima 재표본, 뒤 5 m, 앞 dense 2 s + sparse 4 m, 가까운 점부터 자르기,
    뒤 dense 10 s + sparse 1 m) → validator 곡률. ego 를 경로 위 여러 위치에 두고 최댓값 (C velocity_smoother.param.yaml 값)."""
    total = arclen(path_xy)[-1]
    if total < 0.2:
        return 0.0, 0.0
    fine = resample_akima(path_xy, np.append(np.arange(0.0, total, 0.1), total))
    sf = arclen(fine)
    worst_signed, worst_abs = -1e9, 0.0
    for es in ego_s_list:
        es = min(max(es, 0.0), sf[-1])
        lo = max(0.0, es - 5.0)
        seg = fine[sf >= lo - 1e-9]
        if len(seg) < 3:
            continue
        sseg = arclen(seg)
        front = es - lo
        arcs = vs_resample_arcs(sseg[-1], front, v, 0.2, 0.1, 2.0, 0.5, sparse_min, 180.0, 200.0, sseg[-1] - front)
        if arcs is None:
            continue
        a, end_inc = arcs
        pre = resample_akima(seg, a[a <= sseg[-1] + 1e-9])
        if end_inc and np.hypot(*(pre[-1] - seg[-1])) >= 1e-3:
            pre = np.vstack([pre, seg[-1]])
        ego = fine[min(int(np.searchsorted(sf, es)), len(fine) - 1)]
        pre = pre[int(np.argmin(np.hypot(pre[:, 0] - ego[0], pre[:, 1] - ego[1]))):]
        if len(pre) < 3:
            continue
        sp = arclen(pre)
        arcs2 = vs_resample_arcs(sp[-1], 0.0, v, 0.1, 0.1, 10.0, 0.1, 1.0, 30.0, 300.0, sp[-1])
        if arcs2 is None:
            continue
        b, end2 = arcs2
        post = resample_akima(pre, b[b <= sp[-1] + 1e-9])
        if end2 and np.hypot(*(post[-1] - pre[-1])) >= 1e-3:
            post = np.vstack([post, pre[-1]])
        ks, ka = validator_max_curvature(post)
        worst_signed, worst_abs = max(worst_signed, ks), max(worst_abs, ka)
    return worst_signed, worst_abs


# ---------------------------------------------------------------- 자세 도움
def goal_frame(p, g):
    """자세 p (x, y, yaw rad) 의 goal g (x, y, yaw deg) 좌표계 (종, 횡, yaw deg)."""
    gyaw = math.radians(g[2])
    dx, dy = p[0] - g[0], p[1] - g[1]
    return (math.cos(gyaw) * dx + math.sin(gyaw) * dy, -math.sin(gyaw) * dx + math.cos(gyaw) * dy,
            math.degrees((p[2] - gyaw + math.pi) % (2 * math.pi) - math.pi))


def perturbed(g, lon, lat, yaw_deg):
    gyaw = math.radians(g[2])
    return (g[0] + lon * math.cos(gyaw) - lat * math.sin(gyaw), g[1] + lon * math.sin(gyaw) + lat * math.cos(gyaw), g[2] + yaw_deg)


def densify(arr, step=0.05):
    """(x, y, yaw) 점열 사이를 직선·yaw 보간으로 촘촘히."""
    out = [arr[0]]
    for a, b in zip(arr[:-1], arr[1:]):
        n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / step)))
        dyaw = (b[2] - a[2] + math.pi) % (2 * math.pi) - math.pi
        out += [(a[0] + k / n * (b[0] - a[0]), a[1] + k / n * (b[1] - a[1]), a[2] + k / n * dyaw) for k in range(1, n + 1)]
    return np.array(out)


def grid_values(lo_hi_step):
    lo, hi, st = lo_hi_step
    n = (hi - lo) / st if st > 0 else -1.0
    if lo > hi or st <= 0 or abs(n - round(n)) > 1e-9:  # 빈 격자나 끝값 빠짐은 검사를 공허하게 통과시킨다
        raise SystemExit(f"stop_error_grid 값 {lo_hi_step} 이 [최소 ≤ 최대, 간격 > 0, 나누어떨어짐] 이 아니다")
    return [round(lo + k * st, 6) for k in range(int(round(n)) + 1)]


# ---------------------------------------------------------------- 검사: goal 자세, 창, 구간 계획
class Planner:
    """설치된 A* 와 그 자리 중심 costmap 재칠을 묶은 도우미."""

    def __init__(self, inst, rm, res, n):
        self.fp, self.veh = inst["freespace"], inst["vehicle"]
        self.rm, self.res, self.n = rm, res, n
        self.astar = make_astar(self.fp, self.veh)

    def replica(self, center):
        occ, org = costmap_grid(self.rm, center, self.res, self.n)
        return CollisionReplica(occ, org, self.res, self.veh, self.fp["vehicle_shape_margin_m"], self.fp["theta_size"]), occ, org

    def valid_pybind(self, p):
        """makePlan(p, p) 가 'Invalid start or goal pose' 를 내지 않으면 유효 (A* 판정과 같은 외형 검사)."""
        occ, org = costmap_grid(self.rm, p[:2], self.res, self.n)
        self.astar.setMap(occupancy_msg(occ, org, self.res))
        pose = make_pose(p[0], p[1], math.radians(p[2]))
        try:
            return bool(self.astar.makePlan(pose, pose))
        except RuntimeError as e:
            return False if "Invalid start or goal pose" in str(e) else None

    def plan(self, s, g):
        occ, org = costmap_grid(self.rm, s[:2], self.res, self.n)
        self.astar.setMap(occupancy_msg(occ, org, self.res))
        t0 = time.perf_counter()
        err = ""
        try:
            ok = bool(self.astar.makePlan(make_pose(s[0], s[1], math.radians(s[2])), make_pose(g[0], g[1], math.radians(g[2]))))
        except RuntimeError as e:
            ok, err = False, str(e)
        out = {"ok": ok, "error": err, "plan_s": round(time.perf_counter() - t0, 3)}
        if ok:
            out["arr"] = np.array([[w.pose.position.x, w.pose.position.y,
                                    2 * math.atan2(w.pose.orientation.z, w.pose.orientation.w), float(w.is_back)]
                                   for w in self.astar.getWaypoints().waypoints])
        return out, occ, org


def stop_spare(pl, p, step=0.05, limit=0.6):
    """goal 에서 한 축씩 (왼·오른 횡, 앞·뒤 종, yaw 0) 얼마나 벗어나도 다음 출발이 A* 외형 검사를 통과하는지 [m] (보고용)."""
    out = {}
    for name, (dl, dt) in (("left", (0, 1)), ("right", (0, -1)), ("ahead", (1, 0)), ("behind", (-1, 0))):
        d = 0.0
        while d + step <= limit + 1e-9:
            q = perturbed(p, dl * (d + step), dt * (d + step), 0.0)
            rep, _, _ = pl.replica(q[:2])
            if rep.collides(q[0], q[1], math.radians(q[2]))[0]:
                break
            d += step
        out[name] = round(d, 2)
    return out


def check_goal_poses(pl, poses, spec, low, cap):
    """출발은 그 자세, goal 은 정차 오차 격자의 모든 자세가 그 자리 costmap 에서 A* 외형 검사를 통과해야 한다 (다음 구간
    출발, U astar_search.cpp:146-148). 기본 자세는 pybind 로도 확인하고 실제 간격 하한 (drive_test 정의) 을 잰다.
    격자 밖 여유 (stop_spare) 는 판정에 쓰지 않고 보고만 한다 (얇은 쪽을 보이려고)."""
    lim = spec["limits"]
    grid = [(lo, la, yw) for lo in grid_values(lim["stop_error_grid"]["lon"]) for la in grid_values(lim["stop_error_grid"]["lat"])
            for yw in grid_values(lim["stop_error_grid"]["yaw_deg"])]
    out, ok = {}, True
    for name, p in poses.items():
        trial = [(0.0, 0.0, 0.0)] if name == "S" else grid
        bad = []
        for lo, la, yw in trial:
            q = perturbed(p, lo, la, yw)
            rep, _, _ = pl.replica(q[:2])
            c, why = rep.collides(q[0], q[1], math.radians(q[2]))
            if c:
                bad.append([lo, la, yw, why])
        pyb = pl.valid_pybind(p)
        lb = low(p[0], p[1], math.radians(p[2]))
        r = {"grid_invalid": len(bad), "grid_total": len(trial), "invalid_examples": bad[:5], "pybind_valid": pyb,
             "clearance_lower_bound_m": round(lb, 3), "clearance_at_reach_cap": bool(lb >= cap - 1e-9),
             "stop_spare_m": stop_spare(pl, p)}
        r["ok"] = not bad and pyb is True and lb >= lim["clearance_lower_bound_min"]
        ok &= r["ok"]
        out[name] = r
    return {"ok": ok, "poses": out, "grid": f"{len(grid)} 자세", "clearance_cap_m": round(cap, 3)}


def check_window(route_poses, res, length, ext, spare):
    """연속 두 자세의 축 거리 + 외형 꼭짓점 반경이 창 (축마다 length/2 - res) 에서 spare 이상 남아야 한다."""
    legs, ok = {}, True
    for (na, a), (nb, b) in zip(route_poses[:-1], route_poses[1:]):
        m = length / 2.0 - res - (max(abs(b[0] - a[0]), abs(b[1] - a[1])) + ext)
        legs[f"{na}-{nb}"] = round(m, 2)
        ok &= m >= spare
    return {"ok": ok, "spare_m": legs, "footprint_extent_m": round(ext, 3), "spare_min_m": spare}


def analyze_plan(pl, arr, s, g, low):
    """계획 경로 하나의 e_plan, 부분 궤적, 실제 간격, validator 곡률, 창 조건 (U freespace_planner_node.cpp:164-185)."""
    xy, back = arr[:, :2], arr[:, 3] > 0.5
    lon, lat, dyaw = goal_frame(arr[-1, :3], g)
    out = {"length_m": round(float(arclen(xy)[-1]), 2), "n_wp": int(len(arr)),
           "direction_switches": int(np.sum(back[1:] != back[:-1])),
           "e_plan_lon_m": round(lon, 3), "e_plan_lat_m": round(lat, 3), "e_plan_yaw_deg": round(dyaw, 2)}
    # 계획 첫 점의 출발 자세 좌표계 위치. backward 탐색은 goal 창 (lateral_goal_range 등) 을 출발 쪽에 적용해 첫 점이 로봇 옆으로 떨어진다
    s_lon, s_lat, s_dyaw = (float(v) for v in goal_frame(arr[0, :3], s))
    out.update({"start_offset_lon_m": round(s_lon, 3), "start_offset_lat_m": round(s_lat, 3),
                "start_offset_yaw_deg": round(s_dyaw, 2)})
    rep0, _, _ = pl.replica(s[:2])
    out["last_pose_collides"] = bool(rep0.collides(*arr[-1, :3])[0])
    cut = [0] + [i for i in range(len(back) - 1) if back[i] != back[i + 1]] + [len(back) - 1]
    parts = [xy[cut[k]:cut[k + 1] + 1] for k in range(len(cut) - 1)]
    plen = [float(arclen(p)[-1]) for p in parts]
    out["partials"], out["partial_len_min_m"] = len(parts), round(min(plen), 3)
    out["partials_le_0p5m"] = int(sum(1 for L in plen if L <= 0.5 + 1e-6))
    dense = densify(arr[:, :3])
    cl = np.array([low(x, y, t) for x, y, t in dense])
    k = int(cl.argmin())
    out["clearance_lower_bound_m"] = round(float(cl[k]), 3)
    out["clearance_min_at"] = [round(float(dense[k, 0]), 2), round(float(dense[k, 1]), 2)]
    ch_s, ch_a = -1e9, 0.0
    for p in parts:
        if len(p) >= 3:
            a, b = chain_curvature(p, list(np.arange(0.0, arclen(p)[-1], 0.5)))
            ch_s, ch_a = max(ch_s, a), max(ch_a, b)
    out["validator_chain_signed_max"], out["validator_chain_abs_max"] = round(ch_s, 3), round(ch_a, 3)
    # 창 조건: 경로를 1 m 마다 따라가며 그 자리 중심 costmap 에서 남은 같은 부분 궤적 점 전체를 다시 검사
    hits, checks, last = 0, 0, -1e9
    path_dense = densify(arr[:, :3], 0.1)
    s_d, s_wp = arclen(path_dense[:, :2]), arclen(xy)
    for kd, (vx, vy, _) in enumerate(path_dense):
        if s_d[kd] - last < 1.0:
            continue
        last = s_d[kd]
        i = int(np.searchsorted(s_wp, s_d[kd], side="right") - 1)
        part = int(np.searchsorted(cut, i, side="right") - 1)
        p0, p1 = cut[min(part, len(cut) - 2)], cut[min(part, len(cut) - 2) + 1]
        i_near = int(np.argmin(np.hypot(xy[p0:p1 + 1, 0] - vx, xy[p0:p1 + 1, 1] - vy))) + p0
        rep, _, _ = pl.replica((vx, vy))
        checks += 1
        hits += int(any(rep.collides(*q)[0] for q in arr[i_near:p1 + 1, :3]))
    out["window_checks"], out["window_collision_hits"] = checks, hits
    return out, dense, cl


def narrow_passages(per_leg, pert_paths, extra, half_len, half_width):
    """명목 계획 경로 간격 하한이 전체 최소 + extra 이하인 연속 구간을 찾아, 그 구간 앞뒤 half_len 경로를 덮는 상자
    box = [xmin, ymin, xmax, ymax] (경로 점 범위를 half_width 만큼 키움) 를 낸다. 상자 안을 지나는 흔든 출발 경로의
    간격 하한 최소도 같이 낸다 (폐루프 계획은 정차 오차가 있는 자세에서 시작한다)."""
    floor = min(float(cl.min()) for _, _, cl in per_leg.values())
    th = floor + extra
    out = []
    for leg, (_, dense, cl) in per_leg.items():
        s = arclen(dense[:, :2])
        low = cl <= th
        k = 0
        while k < len(low):
            if not low[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(low) and low[j + 1]:
                j += 1
            m = k + int(np.argmin(cl[k:j + 1]))
            sel = (s >= s[k] - half_len) & (s <= s[j] + half_len)
            pts = dense[sel, :2]
            box = [round(float(pts[:, 0].min()) - half_width, 2), round(float(pts[:, 1].min()) - half_width, 2),
                   round(float(pts[:, 0].max()) + half_width, 2), round(float(pts[:, 1].max()) + half_width, 2)]
            pmin = [float(c[(d[:, 0] >= box[0]) & (d[:, 0] <= box[2]) & (d[:, 1] >= box[1]) & (d[:, 1] <= box[3])].min())
                    for d, c in pert_paths.get(leg, [])
                    if ((d[:, 0] >= box[0]) & (d[:, 0] <= box[2]) & (d[:, 1] >= box[1]) & (d[:, 1] <= box[3])).any()]
            out.append({"leg": leg, "at": [round(float(dense[m, 0]), 2), round(float(dense[m, 1]), 2)],
                        "clearance_lower_bound_m": round(float(cl[m]), 3), "threshold_margin_m": round(th - float(cl[m]), 3),
                        "perturbed_clearance_lower_bound_m": round(min(pmin), 3) if pmin else None, "box": box})
            k = j + 1
    return out, round(floor, 3), round(th, 3)


def plan_ok(a, lim):
    """계획 하나의 판정 (명목·흔든 출발 같은 기준). e_plan 상한은 A* goal 범위 (설정 절반) 보다 좁게 둔다.
    출발 쪽 첫 점 횡 상한은 backward 탐색용이다 (로봇은 옆으로 못 가므로 이 어긋남이 계획 횡 오차에 그대로 들어간다)."""
    return (a["partials_le_0p5m"] == 0 and not a["last_pose_collides"] and a["window_collision_hits"] == 0
            and a["clearance_lower_bound_m"] >= lim["clearance_lower_bound_min"]
            and a["validator_chain_signed_max"] <= lim["chain_curvature_signed_max"]
            and math.hypot(a["e_plan_lon_m"], a["e_plan_lat_m"]) <= lim["e_plan_max_m"]
            and abs(a["e_plan_yaw_deg"]) <= lim["e_plan_yaw_max_deg"]
            and abs(a["start_offset_lat_m"]) <= lim["start_offset_lat_max_m"])


def check_legs(pl, route_poses, spec, low):
    lim = spec["limits"]
    legs, per_leg, pert_paths, plans, warnings, ok = {}, {}, {}, {}, [], True
    keep = ("length_m", "direction_switches", "e_plan_lon_m", "e_plan_lat_m", "e_plan_yaw_deg", "partials_le_0p5m",
            "clearance_lower_bound_m", "clearance_min_at", "validator_chain_signed_max", "validator_chain_abs_max",
            "window_collision_hits", "last_pose_collides", "start_offset_lat_m")
    for (na, s), (nb, g) in zip(route_poses[:-1], route_poses[1:]):
        name = f"{na}-{nb}"
        r, _, _ = pl.plan(s, g)
        rec = {k: v for k, v in r.items() if k != "arr"}
        rec["ok_nominal"] = False
        if r["ok"]:
            a, dense, cl = analyze_plan(pl, r["arr"], s, g, low)
            rec.update(a)
            rec["ok_nominal"] = plan_ok(a, lim)
            per_leg[name] = (r["arr"], dense, cl)
            plans[name] = {"start": list(s), "goal": list(g), "path": np.round(r["arr"], 4).tolist()}
        pert, pert_paths[name] = [], []
        if na != "S":  # 첫 구간은 spawn 에서 출발한다
            for lo, la, yw in spec["perturbed_starts"]:
                ps = perturbed(s, lo, la, yw)
                q, _, _ = pl.plan(ps, g)
                e = {"start_perturb": [lo, la, yw], "ok": q["ok"], "plan_s": q["plan_s"], "error": q["error"]}
                if q["ok"]:
                    a, dense, cl = analyze_plan(pl, q["arr"], ps, g, low)
                    e.update({k: a[k] for k in keep})
                    e["ok"] = plan_ok(a, lim)
                    pert_paths[name].append((dense, cl))
                pert.append(e)
        done = [p for p in pert if "clearance_lower_bound_m" in p]
        rec["perturbed_starts_ok"] = f"{sum(p['ok'] for p in pert)}/{len(pert)}"
        rec["perturbed_clearance_lower_bound_min_m"] = min((p["clearance_lower_bound_m"] for p in done), default=None)
        rec["perturbed_chain_signed_max"] = max((p["validator_chain_signed_max"] for p in done), default=None)
        rec["perturbed_e_plan_dist_max_m"] = max((round(math.hypot(p["e_plan_lon_m"], p["e_plan_lat_m"]), 3) for p in done),
                                                 default=None)
        rec["perturbed_starts"] = pert
        rec["ok"] = rec["ok_nominal"] and all(p["ok"] for p in pert)
        for who, a in [("명목", rec)] + [(f"흔든 출발 {p['start_perturb']}", p) for p in done]:
            if a.get("validator_chain_abs_max", 0.0) > 1.0:  # validator 는 부호 있는 최댓값만 본다 (오른쪽 급회전은 못 거른다)
                warnings.append(f"{name} {who}: 사슬 곡률 |최대| {a['validator_chain_abs_max']} > 1.0")
        ok &= rec["ok"]
        legs[name] = rec
        brief = {k: rec.get(k) for k in ("ok", "plan_s", "length_m", "direction_switches", "e_plan_lon_m", "e_plan_lat_m",
                                         "clearance_lower_bound_m", "validator_chain_signed_max", "perturbed_starts_ok",
                                         "perturbed_clearance_lower_bound_min_m", "perturbed_chain_signed_max")}
        print(f"[make_freespace_map] 구간 {name}: {json.dumps(brief, ensure_ascii=False)}"
              + ("" if r["ok"] else f" 오류 {r['error']}"), flush=True)
    passages, floor, th = narrow_passages(per_leg, pert_paths, lim["narrow_passage_extra"], lim["narrow_passage_half_length"],
                                          pl.veh["width"] / 2.0) if per_leg else ([], None, None)
    for leg, paths in pert_paths.items() if th is not None else ():
        # 좁은 통로는 명목 경로로 정한다. 흔든 출발이 문턱 아래로 내려가는데 상자 밖인 곳은 경고로 알린다
        boxes = [p["box"] for p in passages if p["leg"] == leg]
        worst = None
        for d, c in paths:
            low_pts = c <= th
            for b in boxes:
                low_pts &= ~((d[:, 0] >= b[0]) & (d[:, 0] <= b[2]) & (d[:, 1] >= b[1]) & (d[:, 1] <= b[3]))
            if low_pts.any():
                k = int(np.argmin(np.where(low_pts, c, np.inf)))
                if worst is None or c[k] < worst[0]:
                    worst = (float(c[k]), float(d[k, 0]), float(d[k, 1]))
        if worst:
            warnings.append(f"{leg}: 흔든 출발 간격 하한 {worst[0]:.3f} m 가 좁은 통로 문턱 {th} m 아래인데 상자 밖 "
                            f"({worst[1]:.2f}, {worst[2]:.2f})")
    every = [p for leg in legs.values() for p in leg["perturbed_starts"] if "clearance_lower_bound_m" in p]
    summary = {"ok": ok, "legs": legs, "clearance_floor_m": floor, "narrow_threshold_m": th,
               "perturbed_clearance_floor_m": min((p["clearance_lower_bound_m"] for p in every), default=None),
               "chain_signed_max_nominal": max((leg.get("validator_chain_signed_max", -1e9) for leg in legs.values()), default=None),
               "chain_signed_max_perturbed": max((p["validator_chain_signed_max"] for p in every), default=None),
               "start_offset_lat_abs_max_m": max((abs(p["start_offset_lat_m"]) for p in list(legs.values()) + every
                                                  if "start_offset_lat_m" in p), default=None),
               "warnings": warnings}
    return summary, plans, passages


def check_places(pl, spec, rm, src, region, osm, n_rects, low, cap, ext, res, length):
    """목적지 지점 (spec places) 과 지점 사이 링크를 검사하고, (검사 요약, drive_goals.yaml 에 더할 키) 를 돌려준다.

    지점마다 영역 안·parking_lot 안·더미 차선 거리·도착 yaw 마다 goal 자세 격자를 본다. 후보 링크 (place_graph, 창 식) 마다
    출발 yaw 후보 × (명목 + 흔든 출발 앞 PLACE_PERTURBED_STARTS 개) 를 A* 로 계획해 plan_ok 로 판정하고, 하나라도 지면 그 링크는
    버린다 (보고만). 남은 링크로 모든 지점이 서로 오갈 수 있어야 통과다. spawn 자리의 spawn yaw 출발은 흔들지 않는다
    (check_legs 의 S 와 같다). 지점의 headings (도착 방향 후보, 없으면 동서남북) 는 drive_goals.yaml 에도 그대로 옮긴다.
    spec 에 place_link_pairs ([[이름, 이름]]) 가 있으면 후보 링크를 그 쌍 (양방향) 으로 줄인다 (place_graph.allowed_links).
    """
    lim = spec["limits"]
    names = [p["name"] for p in spec["places"]]
    xy = [(float(p["xy"][0]), float(p["xy"][1])) for p in spec["places"]]
    hd = [tuple(float(h) for h in p.get("headings", pg.CARDINALS)) for p in spec["places"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"places 이름이 겹친다: {names}")
    limit = pg.axis_limit(length, res, ext, lim["window_spare_min"])
    cand = pg.candidate_links(xy, limit)
    if spec.get("place_link_pairs"):  # 이을 쌍을 정해 두면 그 쌍만 (방이 많을 때 벽 너머 쌍을 검사하지 않는다)
        cand = pg.allowed_links(cand, names, spec["place_link_pairs"])
    k0 = pg.at_place(xy, spec["start"], 1.0)
    spawn = None if k0 is None else (k0, float(spec["start"][2]))
    syaws = pg.start_yaws(xy, cand, spawn, hd)
    arrive = {i: sorted({pg.arrival_yaw(xy[a], xy[b], hd[b]) for a, b in cand if b == i}) for i in range(len(xy))}
    perturbs = spec["perturbed_starts"][:PLACE_PERTURBED_STARTS]
    dist = check_lanelet2(osm, n_rects, {n: (x, y, 0.0) for n, (x, y) in zip(names, xy)})["dist_to_lanelet_m"]
    gp = check_goal_poses(pl, {f"{n}@{yaw:g}": (x, y, yaw) for i, (n, (x, y)) in enumerate(zip(names, xy)) for yaw in arrive[i]},
                          spec, low, cap)
    places = {}
    for i, (n, (x, y)) in enumerate(zip(names, xy)):
        c = cell_in(src, x, y)
        r = {"xy": [x, y], "in_region": c is not None and bool(region[c]),
             "strictly_inside_parking_lot": strictly_inside_any(rm, x, y)[0], "dist_to_lanelet_m": dist[n],
             "arrival_yaws_deg": arrive[i], "start_yaws_deg": syaws[i],
             "goal_pose_ok": bool(arrive[i]) and all(gp["poses"][f"{n}@{yaw:g}"]["ok"] for yaw in arrive[i])}
        r["ok"] = (r["in_region"] and r["strictly_inside_parking_lot"] and r["goal_pose_ok"]
                   and r["dist_to_lanelet_m"] >= lim["goal_lanelet_distance_min"])
        places[n] = r
    keep = ("length_m", "clearance_lower_bound_m", "validator_chain_signed_max", "e_plan_lon_m", "e_plan_lat_m",
            "e_plan_yaw_deg", "start_offset_lat_m", "window_collision_hits", "partials_le_0p5m", "last_pose_collides")
    links, kept, n_plans, t0 = {}, [], 0, time.perf_counter()
    for a, b in cand:
        g = (xy[b][0], xy[b][1], pg.arrival_yaw(xy[a], xy[b], hd[b]))
        trials = []
        for sy in syaws[a]:
            s = (xy[a][0], xy[a][1], sy)
            starts = [((0.0, 0.0, 0.0), s)]
            if (a, sy) != spawn:
                starts += [((lo, la, yw), perturbed(s, lo, la, yw)) for lo, la, yw in perturbs]
            for pert, ps in starts:
                q, _, _ = pl.plan(ps, g)
                n_plans += 1
                e = {"start_yaw_deg": sy, "start_perturb": list(pert), "ok": q["ok"], "plan_s": q["plan_s"], "error": q["error"]}
                if q["ok"]:
                    an, _, _ = analyze_plan(pl, q["arr"], ps, g, low)
                    e.update({k: an[k] for k in keep})
                    e["ok"] = plan_ok(an, lim)
                trials.append(e)
        nominal = [e for e in trials if e["start_perturb"] == [0.0, 0.0, 0.0] and "length_m" in e]
        rec = {"goal_yaw_deg": g[2], "start_yaws_deg": syaws[a], "plans": len(trials), "plans_ok": sum(e["ok"] for e in trials),
               "length_m": max((e["length_m"] for e in nominal), default=None),
               "clearance_lower_bound_min_m": min((e["clearance_lower_bound_m"] for e in trials if "clearance_lower_bound_m" in e),
                                                  default=None),
               "plan_s_max": max(e["plan_s"] for e in trials), "failures": [e for e in trials if not e["ok"]][:5]}
        rec["ok"] = rec["plans_ok"] == rec["plans"] and places[names[a]]["ok"] and places[names[b]]["ok"]
        if rec["ok"]:
            kept.append((a, b))
        links[f"{names[a]}→{names[b]}"] = rec
        print(f"[make_freespace_map] 지점 링크 {names[a]}→{names[b]}: {rec['plans_ok']}/{rec['plans']} 통과, 길이 {rec['length_m']} m, "
              f"간격 하한 {rec['clearance_lower_bound_min_m']} m, 계획 최대 {rec['plan_s_max']} s", flush=True)
    connected = pg.strongly_connected(len(xy), kept)
    summary = {"ok": all(r["ok"] for r in places.values()) and connected, "axis_limit_m": round(limit, 3),
               "candidate_links": len(cand), "kept_links": len(kept), "dropped_links": [k for k, r in links.items() if not r["ok"]],
               "strongly_connected": connected, "plans": n_plans, "plan_seconds": round(time.perf_counter() - t0, 1),
               "perturbed_starts": len(perturbs), "goal_pose": {k: v for k, v in gp.items() if k != "poses"},
               "places": places, "links": links}
    keys = {"place_window_m": round(limit, 3),
            "places": [{"name": n, "xy": [x, y], **({"headings": list(h)} if "headings" in p else {})}
                       for n, (x, y), h, p in zip(names, xy, hd, spec["places"])],
            "place_links": [{"from": names[a], "to": names[b], "goal_yaw_deg": links[f"{names[a]}→{names[b]}"]["goal_yaw_deg"],
                             "length_m": links[f"{names[a]}→{names[b]}"]["length_m"]} for a, b in kept]}
    return summary, keys


# ---------------------------------------------------------------- 순환로 차로 (2026-12-06 우측통행)
LANE_LINK_KINDS = ("merge", "exit", "cross_in", "cross_out")


def write_lanes(spec, out):
    """spec road_lanes → 지도 폴더의 road_lanes.yaml·road_lanes_preview.png.

    검사: 차로 마디 벽 거리 ≥ omni CLEARANCE_M, 광장 합류·분기 연결이 하나 이상. 통과해야 yaml 을 쓴다 (먼저 옛 파일을 지워
    omni_planner 가 이 지도와 맞지 않는 차로를 읽지 않게 한다). 미리보기는 실패해도 그린다. 반환 검사 dict."""
    from autoware_isaac_interface import omni_astar as O
    from autoware_isaac_interface.road_lanes import LANES_FILE, RoadLanes

    path = os.path.join(out, LANES_FILE)
    if os.path.exists(path):
        os.remove(path)
    osm = os.path.join(out, "lanelet2_map.osm")
    lanes = RoadLanes.from_spec(spec["road_lanes"])
    om = O.OmniMap.from_osm(osm)
    clear = om.clearance_exact(lanes.lane_xy.reshape(-1, 2))
    links = lanes.plaza_links(lanes.grid_attach(om.field, om.origin, om.res, O.GO_M), om.clearance_exact, O.CLEARANCE_M)
    kinds = {k: sum(1 for lk in links if lk["kind"] == k) for k in LANE_LINK_KINDS}
    link_s = sorted(float(lanes.s[lk["k"]]) for lk in links)
    rep = {"nodes_per_lane": lanes.n, "straight_nodes": int(lanes.straight.sum()), "node_clear_min_m": round(float(clear.min()), 3),
           "node_clear_need_m": O.CLEARANCE_M, "plaza_links": kinds,
           "plaza_link_s_m": [round(link_s[0], 2), round(link_s[-1], 2)] if link_s else None}
    rep["ok"] = bool(clear.min() >= O.CLEARANCE_M and kinds["merge"] >= 1 and kinds["exit"] >= 1)
    if rep["ok"]:
        lanes.dump(path, {"osm_sha256": sha16(osm), "check": {k: v for k, v in rep.items() if k != "ok"}})
    draw_lanes(os.path.join(out, "road_lanes_preview.png"), om, lanes, links, O.GO_M)
    return rep


def draw_lanes(path, om, lanes, links, go):
    """차로 미리보기: 위는 순환로 전체 (칸 2 px), 아래는 광장 연결 둘레 확대 (칸 6 px).

    회색 = 막힘, 연파랑 = 도로 띠, 연초록 = 도로 밖 갈 수 있는 칸 (field ≥ go). 파랑 = 바깥 차로 (반시계), 주황 = 안쪽 차로 (시계),
    노랑 = 가운데선, 회색 눈금 = 유턴 되는 곧은 마디 (10 m 마다), 초록 = 합류·분기, 보라 = 가로지름."""
    from PIL import Image, ImageDraw, ImageFont

    font_path = os.path.expanduser("~/.local/share/fonts/nanum/NanumGothic-Bold.ttf")
    font = ImageFont.truetype(font_path, 18) if os.path.isfile(font_path) else ImageFont.load_default()
    colors = {"merge": (0, 150, 0), "exit": (0, 95, 70), "cross_in": (150, 0, 190), "cross_out": (210, 0, 120)}

    def panel(x0, x1, y0, y1, S):
        ox, oy, res = om.origin[0], om.origin[1], om.res
        H, W = om.shape
        j0, j1 = max(0, int(math.floor((x0 - ox) / res))), min(W, int(math.ceil((x1 - ox) / res)))
        i0, i1 = max(0, int(math.floor((y0 - oy) / res))), min(H, int(math.ceil((y1 - oy) / res)))
        occ, field = om.occ[i0:i1, j0:j1], om.field[i0:i1, j0:j1]
        jj, ii = np.meshgrid(np.arange(j0, j1), np.arange(i0, i1))
        road = lanes.on_road(np.column_stack([ox + (jj.ravel() + 0.5) * res, oy + (ii.ravel() + 0.5) * res])).reshape(occ.shape)
        img = np.full(occ.shape + (3,), 205, np.uint8)
        img[~occ & road] = (215, 222, 242)
        img[~occ & ~road & (field >= go)] = (200, 232, 200)
        img[occ] = (70, 70, 70)
        im = Image.fromarray(img[::-1]).resize(((j1 - j0) * S, (i1 - i0) * S), Image.NEAREST)
        d = ImageDraw.Draw(im)
        X0, Y1 = ox + j0 * res, oy + i1 * res

        def px(p):
            return (p[0] - X0) / res * S, (Y1 - p[1]) / res * S

        cl = lanes.loop._xy[::50]
        d.line([px(p) for p in np.vstack([cl, cl[:1]])], fill=(235, 200, 0), width=2)
        for k in np.nonzero(lanes.straight)[0]:
            if k % 20 == 0:
                d.line([px(lanes.lane_xy[0, k]), px(lanes.lane_xy[1, k])], fill=(150, 150, 150), width=1)
        for lane, col in ((0, (40, 90, 220)), (1, (230, 120, 20))):
            P = lanes.lane_xy[lane]
            d.line([px(p) for p in np.vstack([P, P[:1]])], fill=col, width=2)
            for k in range(0, lanes.n, 40):  # 20 m 마다 진행 방향 화살
                u, v = px(P[k])
                t = lanes.lane_dir[lane, k] * np.array([1.0, -1.0])
                nrm = np.array([-t[1], t[0]])
                tip = np.array([u, v]) + t * 4 * S
                d.polygon([tuple(tip), tuple(np.array([u, v]) + nrm * 2 * S), tuple(np.array([u, v]) - nrm * 2 * S)], fill=col)
        for lk in links:
            d.line([px(p) for p in lk["pts"]], fill=colors[lk["kind"]], width=1 if S < 4 else 2)
        return im

    xs, ys = lanes.center[:, 0], lanes.center[:, 1]
    m = lanes.w + 8.0
    top = panel(xs.min() - m, xs.max() + m, ys.min() - m, ys.max() + m, 2)
    panels = [top]
    if links:
        P = np.concatenate([lk["pts"] for lk in links])
        panels.append(panel(P[:, 0].min() - 4, P[:, 0].max() + 4, P[:, 1].min() - 4, P[:, 1].max() + 4, 6))
    Wd = max(p.size[0] for p in panels)
    head = 34
    out_im = Image.new("RGB", (Wd, sum(p.size[1] for p in panels) + head * len(panels)), (255, 255, 255))
    d = ImageDraw.Draw(out_im)
    y = 0
    for k, p in enumerate(panels):
        cap = ("순환로 차로 — 파랑 바깥 차로 (반시계) · 주황 안쪽 차로 (시계) · 노랑 가운데선 · 회색 눈금 유턴 되는 곧은 마디"
               if k == 0 else "광장 연결 확대 — 초록 합류·분기 (우회전) · 보라 가로지름 (좌회전, 벌점) · 연초록 도로 밖 갈 수 있는 칸")
        d.text((8, y + 6), cap, font=font, fill=(0, 0, 0))
        out_im.paste(p, (0, y + head))
        y += head + p.size[1]
    out_im.save(path)


# ---------------------------------------------------------------- 미리보기와 main
def draw(path, src, region, rm, poses, dummy, plans):
    from PIL import Image, ImageDraw

    x0, y0 = src["origin"]
    H, W = src["free"].shape
    img = np.full((H, W, 3), 255, np.uint8)
    img[src["indoor"] & ~src["obst"]] = (225, 225, 225)
    img[region] = (190, 220, 190)
    img[src["obst"]] = (60, 60, 60)
    im = Image.fromarray(img[::-1]).resize((W * 2, H * 2), Image.NEAREST)
    d = ImageDraw.Draw(im)

    def px(x, y):
        return (x - x0) / SRC_RES * 2, (H - (y - y0) / SRC_RES) * 2

    for xa, xb, ya, yb in rm:
        d.rectangle([*px(xa, yb), *px(xb, ya)], outline=(40, 120, 220))
    (dxa, dxb), dy, hw = dummy["x"], dummy["y"], dummy["width"] / 2
    d.rectangle([*px(dxa, dy + hw), *px(dxb, dy - hw)], outline=(220, 0, 0), width=2)
    for p in plans.values():
        d.line([px(q[0], q[1]) for q in p["path"]], fill=(230, 120, 0), width=2)
    for n, (x, y, yaw) in poses.items():
        u, v = px(x, y)
        d.ellipse([u - 6, v - 6, u + 6, v + 6], outline=(200, 0, 0), width=2)
        d.line([u, v, u + 16 * math.cos(math.radians(yaw)), v - 16 * math.sin(math.radians(yaw))], fill=(200, 0, 0), width=2)
        d.text((u + 8, v + 4), n, fill=(200, 0, 0))
    im.save(path)


def main():
    ap = argparse.ArgumentParser(description="Autoware 공간 제약 (parking_lot) 지도 만들기")
    ap.add_argument("--spec", default=None, help="설계 YAML (기본: 패키지 share 의 config/freespace/hospital_freespace.yaml)")
    ap.add_argument("--out-dir", default=None, help="출력 폴더 (기본: spec out_dir)")
    ap.add_argument("--check-legs", action="store_true", help="(기본으로 켜져 있다, 예전 명령 호환용)")
    ap.add_argument("--no-check-legs", action="store_true",
                    help="구간 계획 검사를 건너뛴다 (narrow_passages·freespace_plans.json 을 내지 않는다)")
    ap.add_argument("--lanes-only", action="store_true",
                    help="지도는 다시 만들지 않고 spec road_lanes 로 차로 파일 (road_lanes.yaml·road_lanes_preview.png) 만 쓴다")
    from rclpy.utilities import remove_ros_args

    args = ap.parse_args(remove_ros_args(sys.argv)[1:])  # 모르는 인자는 거부한다
    check_legs_on = not args.no_check_legs
    spec_path = args.spec or os.path.join(share(PKG), "config/freespace/hospital_freespace.yaml")
    spec = load_spec(spec_path)
    out = os.path.realpath(os.path.expanduser(args.out_dir) if args.out_dir else spec["out_dir"])
    if args.lanes_only:
        osm = os.path.join(out, "lanelet2_map.osm")
        if not spec.get("road_lanes"):
            raise SystemExit(f"{spec_path} 에 road_lanes 가 없다")
        if not os.path.exists(osm) or ET.parse(osm).getroot().get("generator") != "make_freespace_map":
            raise SystemExit(f"{osm} 가 없거나 make_freespace_map 이 만든 지도가 아니다 (먼저 지도를 만든다)")
        lr = write_lanes(spec, out)
        print(f"[make_freespace_map] 차로 {json.dumps(lr, ensure_ascii=False)} → {out} ({'통과' if lr['ok'] else '실패'})", flush=True)
        return 0 if lr["ok"] else 1
    inputs =[spec["occupancy_pcd"], spec["pointcloud_map"]] + ([spec["lidar_pcd"]] if spec.get("lidar_pcd") else []) \
        + ([spec["surface"]["pcd"]] if spec.get("surface") else [])
    missing = [p for p in inputs + [spec_path] if not os.path.isfile(p)]
    if missing:  # 출력을 쓰기 전에 멈춘다 (새 출력과 옛 보고서가 섞이지 않게)
        raise SystemExit(f"입력 파일이 없다: {missing}")
    input_info = {k: {"path": spec[k], "sha256": sha16(spec[k]), "size_bytes": os.path.getsize(spec[k])}
                  for k in ("occupancy_pcd", "lidar_pcd", "pointcloud_map") if spec.get(k)}
    if spec.get("surface"):
        p = spec["surface"]["pcd"]
        input_info["surface_pcd"] = {"path": p, "sha256": sha16(p), "size_bytes": os.path.getsize(p)}
    if out in {os.path.realpath(os.path.dirname(p)) for p in inputs} | {os.path.dirname(os.path.realpath(p)) for p in inputs}:
        raise SystemExit(f"출력 폴더 {out} 가 입력 지도 폴더와 같다 (입력을 덮어쓰지 않는다)")
    osm = os.path.join(out, "lanelet2_map.osm")
    pcd_link = os.path.join(out, "pointcloud_map.pcd")
    if os.path.lexists(pcd_link) and not os.path.islink(pcd_link):
        raise SystemExit(f"{pcd_link} 가 symlink 가 아닌 실제 파일이다 (다른 지도 폴더로 보여 덮어쓰지 않는다)")
    if os.path.exists(osm) and ET.parse(osm).getroot().get("generator") != "make_freespace_map":
        raise SystemExit(f"{osm} 가 make_freespace_map 이 만든 지도가 아니다 (덮어쓰지 않는다)")
    inst = installed()
    res, length = spec["costmap"]["resolution"], spec["costmap"]["length"]
    cm_inst = inst["costmap"]
    if (cm_inst["grid_resolution"], cm_inst["grid_length_x"], cm_inst["grid_length_y"]) != (res, length, length):
        raise SystemExit(f"spec costmap ({res}, {length}) 이 설치된 costmap_generator ({cm_inst['grid_resolution']}, "
                         f"{cm_inst['grid_length_x']}, {cm_inst['grid_length_y']}) 와 다르다 (isaac.patch 적용·빌드 확인)")
    # 격자 정렬과 칠하기 재현의 전제: 격자 중심 오프셋이 res 배수, parking_lot 만 자유로 칠함 (더미 lanelet 은 칠하지 않음)
    pos_ok = all(abs(cm_inst[k] / res - round(cm_inst[k] / res)) < 1e-9 for k in ("grid_position_x", "grid_position_y"))
    if not (pos_ok and cm_inst["use_parkinglot"] and not cm_inst["use_wayarea"]):
        raise SystemExit("설치된 costmap_generator 가 전제 (grid_position 이 res 배수, use_parkinglot true, use_wayarea false) 와 다르다")
    if inst["freespace"]["planning_algorithm"] != "astar":
        raise SystemExit(f"설치된 freespace_planner 가 astar 가 아니다 ({inst['freespace']['planning_algorithm']}). 이 도구는 A* 로 검사한다")
    os.makedirs(out, exist_ok=True)
    rep_path = os.path.join(out, "freespace_report.json")
    goals_path = os.path.join(out, "drive_goals.yaml")
    had_passages = os.path.exists(goals_path) and bool((yaml.safe_load(open(goals_path)) or {}).get("narrow_passages"))
    if os.path.exists(rep_path):
        os.remove(rep_path)  # 실패로 끝나도 이전 'ok' 보고서가 새 출력 옆에 남지 않게

    start = tuple(spec["start"])
    goals = {n: tuple(spec["goals"][n]["pose"]) for n in spec["route"]}
    poses = {"S": start, **goals}
    route_poses = [("S", start)] + [(n, goals[n]) for n in spec["route"]]
    reg = spec["region"]
    src = source_masks(spec)
    core, region = region_open(src, reg["seed"], reg["reach"], reg.get("exclude_boxes") or ())
    n_cells = int(round(length / res))
    cm = coarse_mask(src, region, res, lattice_offset(res, n_cells))
    rects = rectangles(cm["mask"])
    rm = rects_metric(cm, rects, spec["inflate"])
    dummy = spec["dummy_lanelet"]

    write_osm(osm, rm, dummy)
    osm_sha = sha16(osm)
    with open(os.path.join(out, "map_projector_info.yaml"), "w") as f:
        f.write("projector_type: Local\n")
    if os.path.islink(pcd_link):
        os.remove(pcd_link)
    os.symlink(os.path.relpath(spec["pointcloud_map"], out), pcd_link)
    np.savez_compressed(os.path.join(out, "freespace_masks.npz"), core=core, region=region, coarse=cm["mask"],
                        x_edges=cm["x_edges"], y_edges=cm["y_edges"], rects=rm, origin=np.array(src["origin"]),
                        obst=src["obst"], indoor=src["indoor"], free=src["free"], src_res=SRC_RES, res=res, n_cells=n_cells,
                        reach=reg["reach"])

    checks = {"format": check_format(osm, len(rects), dummy["id"])}
    ll = check_lanelet2(osm, len(rects), poses)
    checks["lanelet2_load"] = ll
    mism = {}
    for n, (x, y, _) in poses.items():
        occ, org = costmap_grid(rm, (x, y), res, n_cells)
        xs, ys = org[0] + (np.arange(n_cells) + 0.5) * res, org[1] + (np.arange(n_cells) + 0.5) * res
        kx = np.floor((xs - cm["x_edges"][0]) / res + 1e-9).astype(int)
        ky = np.floor((ys - cm["y_edges"][0]) / res + 1e-9).astype(int)
        okx, oky = (kx >= 0) & (kx < cm["mask"].shape[1]), (ky >= 0) & (ky < cm["mask"].shape[0])
        want = np.zeros((n_cells, n_cells), bool)
        want[np.ix_(oky, okx)] = cm["mask"][np.ix_(ky[oky], kx[okx])]
        mism[n] = int(((~occ) != want).sum())
    checks["reraster"] = {"ok": all(v == 0 for v in mism.values()), "mismatch_cells": mism}
    in_region = {n: cell_in(src, x, y) is not None and bool(region[cell_in(src, x, y)]) for n, (x, y, _) in poses.items()}
    excluded = {k: strictly_inside_any(rm, x, y)[1] == 0 for k, (x, y) in reg["must_exclude_points"].items()}  # 닫힌 직사각형 어디에도 없음
    checks["region"] = {"ok": all(in_region.values()) and all(excluded.values()), "poses_in_region": in_region,
                        "must_exclude_outside": excluded}
    inside = {n: dict(zip(("ok", "containing", "on_edge"), strictly_inside_any(rm, x, y))) for n, (x, y, _) in poses.items()}
    (dxa, dxb), dyc, dhw = dummy["x"], dummy["y"], dummy["width"] / 2
    overlap = int(((rm[:, 0] < dxb) & (rm[:, 1] > dxa) & (rm[:, 2] < dyc + dhw) & (rm[:, 3] > dyc - dhw)).sum())
    i0, j0 = cell_of(src, dxa, dyc - dhw)
    i1, j1 = cell_of(src, dxb, dyc + dhw)
    H, W = src["indoor"].shape
    ia, ib, ja, jb = max(i0, 0), max(min(i1 + 1, H), 0), max(j0, 0), max(min(j1 + 1, W), 0)  # 격자 밖 (음수 칸) 은 건물 밖
    dummy_indoor = int(src["indoor"][ia:ib, ja:jb].sum()) if ia < ib and ja < jb else 0
    far = {n: d >= spec["limits"]["goal_lanelet_distance_min"] for n, d in ll["dist_to_lanelet_m"].items()}
    checks["scenario_conditions"] = {
        "ok": all(v["ok"] for v in inside.values()) and overlap == 0 and dummy_indoor == 0 and all(far.values()),
        "strictly_inside_parking_lot": inside, "dummy_overlaps_parking_lot": overlap, "dummy_indoor_cells": dummy_indoor,
        "lanelet_far_enough": far}

    from autoware_isaac_interface.drive_test import CELL_HALF_DIAG, Clearance

    clear = Clearance(spec["occupancy_pcd"])

    def low(x, y, yaw):
        """drive_test 간격 하한 (베이스+접은 팔 상자 3D 대 점유 칸 중심, 칸 반대각선을 뺌). reach 에서 잘린다."""
        return clear(x, y, 0.0, yaw) - CELL_HALF_DIAG

    pl = Planner(inst, rm, res, n_cells)
    checks["goal_pose"] = check_goal_poses(pl, poses, spec, low, clear.reach - CELL_HALF_DIAG)
    veh, mg = inst["vehicle"], inst["freespace"]["vehicle_shape_margin_m"]
    b2b = veh["rear_overhang"] + mg / 2.0
    ext = math.hypot(max(b2b, veh["length"] + mg - b2b), (veh["width"] + mg) / 2.0)
    checks["window"] = check_window(route_poses, res, length, ext, spec["limits"]["window_spare_min"])
    plans, passages = {}, []
    plans_path = os.path.join(out, "freespace_plans.json")
    if check_legs_on:
        checks["legs"], plans, passages = check_legs(pl, route_poses, spec, low)
        json.dump({"spec": spec_path, "osm_sha256": osm_sha, "freespace_param_sha256": inst["sha256"]["freespace"],
                   "plans": plans}, open(plans_path, "w"), ensure_ascii=False)
        for w in checks["legs"]["warnings"]:
            print(f"[make_freespace_map] 경고 {w}", flush=True)
    else:
        if os.path.exists(plans_path):
            os.remove(plans_path)  # 이 지도와 맞지 않을 수 있는 이전 계획을 남기지 않는다
        if had_passages:
            print("[make_freespace_map] 경고 구간 검사를 건너뛰어 이전 drive_goals.yaml 의 narrow_passages 가 빠진다", flush=True)
    place_keys = {}
    if spec.get("places"):
        checks["places"], place_keys = check_places(pl, spec, rm, src, region, osm, len(rects), low, clear.reach - CELL_HALF_DIAG,
                                                    ext, res, length)

    goals_out = {"planner": "freespace", "route_lanelet_id": dummy["id"], "lanelet_map": osm, "osm_sha256": osm_sha,
                 "clearance_pcd": spec["occupancy_pcd"],
                 "costmap": {"resolution": res, "length": length, "footprint_extent_m": round(ext, 3)},
                 "spawn": list(start), "names": list(spec["route"]), "goals": [list(goals[n]) for n in spec["route"]]}
    if passages:
        goals_out["narrow_passages"] = passages
    goals_out.update(place_keys)
    if spec.get("road_lanes"):
        checks["road_lanes"] = write_lanes(spec, out)
    elif os.path.exists(os.path.join(out, "road_lanes.yaml")):
        os.remove(os.path.join(out, "road_lanes.yaml"))  # 차로가 없는 설계면 옛 차로 파일을 남기지 않는다
    with open(goals_path, "w") as f:
        f.write("# make_freespace_map 이 만든 drive_test 입력 (planner: freespace 면 /api/routing/set_route segments 로 준다, yaw deg)\n")
        yaml.safe_dump(goals_out, f, allow_unicode=True, sort_keys=False)

    rep = {"spec": spec_path, "spec_sha256": sha16(spec_path), "inputs": input_info, "legs_checked": check_legs_on,
           "installed_param_sha256": inst["sha256"], "vehicle": inst["vehicle"],
           "costmap": {"resolution": res, "length": length, "cells": n_cells, "lattice_offset_m": lattice_offset(res, n_cells)},
           "region": {"allowed_mode": src["allowed_mode"], "reach_m": reg["reach"],
                      "free_area_m2": round(float(src["free"].sum()) * SRC_RES ** 2, 1),
                      "region_area_m2": round(float(region.sum()) * SRC_RES ** 2, 1),
                      "coarse_free_area_m2": round(float(cm["mask"].sum()) * res ** 2, 1),
                      "lidar_only_obstacle_cells": src["lidar_only_cells"]},
           "polygons": {"count": len(rects), "inflate_m": spec["inflate"]},
           "osm_sha256": osm_sha, "pointcloud_map_link": os.readlink(pcd_link),
           "narrow_passages": passages, "checks": checks}
    rep["ok"] = all(c["ok"] for c in checks.values())
    json.dump(rep, open(rep_path, "w"), indent=1, ensure_ascii=False)
    draw(os.path.join(out, "freespace_preview.png"), src, region, rm, poses, dummy, plans)
    for k, c in checks.items():
        print(f"[make_freespace_map] 검사 {k}: {'통과' if c['ok'] else '실패'}", flush=True)
    print(f"[make_freespace_map] 직사각형 {len(rects)}, 영역 {rep['region']['region_area_m2']} m², 좁은 통로 {len(passages)}, "
          f"→ {out} ({'통과' if rep['ok'] else '실패'}{'' if check_legs_on else ', 구간 검사 생략'})", flush=True)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
